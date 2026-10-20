"""JAX port (spec D.1, D.5.1): models_jax.save -> models.Net.load gives the numpy forward pass of the JAX net to 1e-6 on 100
random inputs, for every architecture used by the scheme; the pickle loads with jax blocked; the JAX Adam step equals the
numpy Adam step (coupled L2); balanced_subsample policies. The jax tests skip when jax is not installed."""
import os, sys, pickle, subprocess, tempfile, numpy as np, pytest
try:
    import jax  # noqa: F401
    from HighOrderIntegration.ml import models_jax as mj
    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False
from HighOrderIntegration.ml.training import datasets

ARCHS = ['estimator', 'tiny2', 'tiny', 'small', 'small3', 'mid', 'medium', 'dilated', 'tiny5', 'linear']

def _skip():
    if HAVE_JAX: return False
    if hasattr(pytest, 'skip'): pytest.skip('jax not installed')
    return True

def _random_params(spec, rng):
    """random non-symmetric weights AND biases (not the init: zero biases would hide a bias-order error)"""
    return [rng.standard_normal(s) * 0.5 for s in mj.shapes(spec)]

def _inputs(spec, rng, B=100, n=37):
    return rng.standard_normal((B, 9)) if spec[0][0] == 'dense' else rng.standard_normal((B, spec[0][1], n))

@pytest.mark.parametrize('name', ARCHS)
def test_roundtrip_numpy_load(name):
    if _skip(): return
    rng = np.random.default_rng(7); spec = mj.arch(name); p = _random_params(spec, rng); x = _inputs(spec, rng)
    y_jax = np.asarray(mj.forward(mj.to_device(p), mj.jnp.asarray(x), spec))
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'w.pkl'); mj.save(f, p, dict(arch=name, mu=np.zeros(9)), spec)
        net = mj.numpy_net(spec, seed=123); meta = net.load(f)           # the scheme's loader, unchanged
        raw = pickle.load(open(f, 'rb'))
        assert len(raw['params']) == len(net.params()) == len(mj.shapes(spec))
        for q, r in zip(raw['params'], net.params()): assert type(q) is np.ndarray and q.dtype == np.float64 and q.shape == r.shape
        assert type(meta['mu']) is np.ndarray and meta['arch'] == name
        y_np = net.forward(x)
        assert y_np.shape == y_jax.shape and np.abs(y_np - y_jax).max() <= 1e-6 * max(1.0, np.abs(y_np).max()), np.abs(y_np - y_jax).max()
        # the file must load in a process where jax cannot be imported
        code = "import sys, pickle; sys.modules['jax'] = None; sys.modules['jaxlib'] = None; d = pickle.load(open(sys.argv[1], 'rb')); print(len(d['params']))"
        out = subprocess.run([sys.executable, '-c', code, f], capture_output=True, text=True)
        assert out.returncode == 0 and out.stdout.strip() == str(len(p)), out.stderr

@pytest.mark.parametrize('name', ['estimator', 'small'])
def test_init_matches_numpy(name):
    if _skip(): return
    spec = mj.arch(name); p = mj.init(spec, np.random.default_rng(3)); net = mj.numpy_net(spec, seed=3)
    for a, b in zip(p, net.params()): assert np.array_equal(a, b)

def test_adam_step_matches_numpy():
    if _skip(): return
    from HighOrderIntegration.ml.models import Adam
    rng = np.random.default_rng(1); spec = mj.arch('small'); p0 = _random_params(spec, rng)
    x = rng.standard_normal((5, 10, 16)); y = rng.standard_normal((5, 1, 16))
    net = mj.numpy_net(spec); [q.__setitem__(Ellipsis, r) for q, r in zip(net.params(), p0)]
    opt = Adam(net.params(), lr=2e-3, wd=1e-6)
    step = mj.make_step(spec, wd=1e-6); p = mj.to_device(p0); st = mj.adam_init(p); m, v = st['m'], st['v']
    for t in (1, 2, 3):
        d = net.forward(x) - y; net.backward(2 * d / d.size); opt.step(net.grads())
        p, m, v, _ = step(p, m, v, mj.jnp.float64(t), mj.jnp.float64(2e-3), mj.jnp.asarray(x), mj.jnp.asarray(y))
    for a, b in zip(mj.to_numpy(p), net.params()): assert np.abs(a - b).max() < 1e-12

def _fake(avail):
    return [dict(kind=b[0], M=b[1], N=b[2], label=f'{b}', split='s', _folder=str(b), _idx=i) for b, n in avail.items() for i in range(n)]

def test_balanced_subsample_policies():
    avail = {('F1', 128, 4): 3, ('F1', 128, 8): 50, ('F2', 64, 4): 10, ('F2', 64, 8): 200}
    recs = _fake(avail)
    sel_e, bal_e = datasets.balanced_subsample(recs, 100, seed=0, policy='equal')
    sel_r, bal_r = datasets.balanced_subsample(recs, 100, seed=0, policy='redistribute')
    assert len(sel_e) == 3 + 25 + 10 + 25 and len(sel_r) == 100
    assert bal_r['F1|M128|Nt4']['taken'] == 3 and bal_r['F2|M64|Nt4']['taken'] == 10 and bal_r['F1|M128|Nt8']['taken'] + bal_r['F2|M64|Nt8']['taken'] == 87
    assert abs(bal_r['F1|M128|Nt8']['taken'] - bal_r['F2|M64|Nt8']['taken']) <= 1
    # seeded and independent of the input order; never more than K; K above the total gives everything
    sel_r2, _ = datasets.balanced_subsample(list(reversed(recs)), 100, seed=0)
    key = lambda r: (r['label'], r['_idx'])
    assert sorted(map(key, sel_r)) == sorted(map(key, sel_r2))
    assert len(datasets.balanced_subsample(recs, 10 ** 6, seed=1)[0]) == len(recs)

# ---- gate fixes (S3 review A1, A2, A3, A5) ----
from HighOrderIntegration.ml.training import acceptance_jax as acc

def test_verdict_requires_the_preregistered_seed_set():
    assert acc.verdict([0.040, 0.041], [0.0405])['passed'] is False                       # A1: 2 + 1 seeds is a FAIL
    five = [0.040, 0.041, 0.042, 0.043, 0.044]
    assert acc.verdict(five, five)['passed'] is True
    assert acc.verdict(five, five[:4])['passed'] is False                                  # a missing jax seed
    assert acc.verdict(dict(enumerate(five)), {s + 1: v for s, v in enumerate(five)})['passed'] is False   # seed sets differ
    assert acc.verdict(five, five[:4] + [float('nan')])['passed'] is False                 # non-finite
    assert acc.verdict(five, [0.040, 0.041, 0.042, 0.043, 0.0475])['passed'] is False      # outside [min - s, max + s]

def deploy_stamp(d, commit='abcdef1234567890'):
    """a DEPLOYED_COMMIT.txt in d (R5 format: commit, then 'sha256  relpath' of the bound code files), exported via
    $HOI_DEPLOYED_COMMIT; returns its path"""
    import hashlib
    f = os.path.join(d, 'DEPLOYED_COMMIT.txt'); lines = [commit]
    for cf in acc.code_files():
        lines.append(hashlib.sha256(open(cf, 'rb').read()).hexdigest() + '  ' + os.path.relpath(cf, d).replace('\\', '/'))
    open(f, 'w').write('\n'.join(lines) + '\n'); os.environ['HOI_DEPLOYED_COMMIT'] = f
    return f

def test_marker_is_bound_to_code_data_and_models():
    import json
    from HighOrderIntegration import paths
    old = paths.MODELS; old_env = os.environ.get('HOI_DEPLOYED_COMMIT')
    with tempfile.TemporaryDirectory() as d:
        try:
            paths.MODELS = d
            assert acc.marker_problems()                                                   # no marker -> refused
            deploy_stamp(d); f53 = os.path.join(d, 'd53.json'); open(f53, 'w').write('{}')
            from HighOrderIntegration.ml.training import d53 as D
            m = dict(accepted=True, fingerprint=acc.fingerprint(), models=os.path.abspath(d), commit='abcdef1', d53=f53, d53_file_sha256=D.sha256_file(f53))
            json.dump(m, open(os.path.join(d, acc.MARKER), 'w'), default=str)
            assert acc.marker_problems() == [], acc.marker_problems()
            for k, v in (('commit', None), ('commit', '1234567'), ('d53_file_sha256', 'x')):  # 19 Oct: commit stamp + D.5.3 file bound
                json.dump(dict(m, **{k: v}), open(os.path.join(d, acc.MARKER), 'w'), default=str)
                assert acc.marker_problems(), k
            json.dump(m, open(os.path.join(d, acc.MARKER), 'w'), default=str)
            for k, v in (('code_sha256', '0' * 64), ('legacy_counts_sha256', 'x'), ('data', 'elsewhere')):
                bad = dict(m, fingerprint=dict(m['fingerprint'], **{k: v})); json.dump(bad, open(os.path.join(d, acc.MARKER), 'w'), default=str)
                assert any(k in p for p in acc.marker_problems()), k
            json.dump(dict(m, models='/some/other/models'), open(os.path.join(d, acc.MARKER), 'w'), default=str)
            assert acc.marker_problems()
            json.dump(dict(m, accepted=False), open(os.path.join(d, acc.MARKER), 'w'), default=str)
            assert acc.marker_problems()
        finally:
            paths.MODELS = old
            if old_env is None: os.environ.pop('HOI_DEPLOYED_COMMIT', None)
            else: os.environ['HOI_DEPLOYED_COMMIT'] = old_env

def test_no_gate_only_for_legacy_runs():
    g = acc.gate('legacy_train_small,legacy_train_small2', 'legacy_val_clean', no_gate=True)
    assert g['no_gate'] is True and g['checked'] is False
    for tr, va in (('train', 'val'), ('legacy_train_small', 'val')):
        try: acc.gate(tr, va, no_gate=True); raise AssertionError('--no-gate accepted for a non-legacy run')
        except SystemExit: pass

def test_two_resolution_groups_match_numpy_loop():
    """A5: two resolution groups (first-appearance order 24 then 16), per-group permutations, one Adam, val = unweighted mean
    of the per-group MSE: models_jax.fit against a verbatim copy of train_predictor.main's loop, 2 epochs, same seed"""
    if _skip(): return
    from HighOrderIntegration.ml.models import Adam
    from HighOrderIntegration.ml.training.train_predictor import _stack
    rng = np.random.default_rng(5); ns = [24, 16, 24, 16, 24] * 9 + [16] * 7           # unequal group sizes: 27 and 25
    X = [rng.standard_normal((10, n)) for n in ns]; Y = [0.1 * rng.standard_normal((1, n)) for n in ns]
    Xv = [rng.standard_normal((10, n)) for n in [16] * 3 + [24] * 11]; Yv = [0.1 * rng.standard_normal((1, n)) for n in [16] * 3 + [24] * 11]
    G, Gv = _stack(X, Y), _stack(Xv, Yv); assert list(G) == [24, 16] and list(Gv) == [16, 24]
    spec = mj.arch('small', 10)
    r = np.random.default_rng(0); net = mj.numpy_net(spec); p0 = mj.init(spec, r)
    for q, s_ in zip(net.params(), p0): q[...] = s_
    opt = Adam(net.params(), lr=2e-3, wd=1e-6); hist = []
    for ep in range(2):                                                                  # train_predictor.py loop, verbatim
        tl = 0.0; cnt = 0
        for n, (A, B) in G.items():
            perm = r.permutation(len(A))
            for i in range(0, len(A), 32):
                idx = perm[i:i + 32]; out = net.forward(A[idx]); diff = out - B[idx]; tl += float(np.mean(diff ** 2)) * len(idx); cnt += len(idx)
                net.backward(2 * diff / diff.size); opt.step(net.grads())
        vl = float(np.mean([np.mean((net.forward(A) - B) ** 2) for A, B in Gv.values()])); hist.append((tl / cnt, vl))
    r2 = np.random.default_rng(0); q0 = mj.init(spec, r2)
    pj, info = mj.fit(q0, spec, list(G.values()), list(Gv.values()), r2, 32, epochs=2, patience=50)
    for (a0, a1), (b0, b1) in zip(hist, info['history']): assert abs(a0 - b0) <= 1e-12 * a0 and abs(a1 - b1) <= 1e-12 * a1, (hist, info['history'])
    pooled = float(np.mean(np.concatenate([(net.forward(A) - B).ravel() ** 2 for A, B in Gv.values()])))
    assert abs(pooled - info['history'][-1][1]) > 1e-9 * pooled                            # the metric is NOT the pooled MSE
    if info['best_epoch'] == 1:
        for a_, b_ in zip(net.params(), pj): assert np.abs(a_ - b_).max() < 1e-12

def test_d5_rule_curves_and_mean():
    """D.5 rule (ruling 18 Oct evening): curves must match AND |dmean| <= 2 sigma; a seed outside the band is then accepted, flagged"""
    npv = dict(enumerate([0.0384651, 0.0387521, 0.0380846, 0.0374659, 0.0385310])); jx = dict(enumerate([0.0384335, 0.0392721, 0.0380925, 0.0374659, 0.0384774]))   # the 18 Oct laptop values
    v = acc.verdict(npv, jx); assert v['all_jax_in_band'] is False and v['mean_within_2sigma'] is True
    r = acc.d5_rule(v, curves_ok=True); assert r['passed'] is True and r['band_exception'] is True
    assert acc.d5_rule(v, curves_ok=False)['passed'] is False                                  # no curves match -> nothing passes
    far = dict(enumerate([0.045] * 5)); assert acc.d5_rule(acc.verdict(npv, far), True)['passed'] is False   # mean off by >> 2 sigma
    assert acc.d5_rule(acc.verdict(npv, {0: 0.0385}), True)['passed'] is False                 # A1 still binds: seed sets
    ok = acc.d5_rule(acc.verdict(npv, npv), True); assert ok['passed'] is True and ok['band_exception'] is False

def test_fixed_epoch_curves_estimator_tiny():
    """the fixed-epoch mechanism on synthetic data: numpy models.train (no early stop) vs models_jax.fit(patience=None)"""
    if _skip(): return
    from HighOrderIntegration.ml.models import train as np_train
    rng = np.random.default_rng(2); X = rng.standard_normal((300, 9)); Y = np.tanh(X[:, :1]) * 0.3; Xv = rng.standard_normal((50, 9)); Yv = np.tanh(Xv[:, :1]) * 0.3
    spec = mj.arch('estimator'); nn = mj.numpy_net(spec, seed=4)
    _, hn = np_train(nn, X, Y, Xv, Yv, epochs=5, batch=64, lr=2e-3, patience=6)
    _, info = mj.fit(mj.init(spec, np.random.default_rng(4)), spec, [(X, Y)], [(Xv, Yv)], np.random.default_rng(0), 64, epochs=5, patience=None)
    assert len(hn) == len(info['history']) == 5
    for (a0, a1), (b0, b1) in zip(hn, info['history']): assert abs(a0 - b0) <= 1e-10 * a0 and abs(a1 - b1) <= 1e-10 * a1

def test_curve_rule_r1():
    """R1 (19 Oct): round-off (<= 1e-12) before the control's onset, <= 10x the one-ulp control after; finite guards"""
    E = 50; e = np.arange(E); base = np.stack([1.0 / (1 + e), 2.0 / (1 + e)], 1)       # (train, val)
    grow = np.where(e < 20, 1e-15, 3e-15 * 10.0 ** ((e - 20) / 4.0))[:, None]          # control gap: crosses 1e-12 at epoch 31
    J = base; C = J * (1 + grow); ok = J * (1 + grow / 5)                               # numpy 5x closer than the control
    r = acc.curve_rule(ok, J, C)
    assert r['passed'] is True and r['onset_epoch'] == 31 and r['max_ratio_post_onset'] < 10 * (1 + 1e-9)
    assert abs(r['final_gap'][1] / r['final_control_gap'][1] - 0.2) < 1e-3
    assert acc.curve_rule(J * (1 + 20 * grow), J, C)['epochs_failing_b']                   # 20x the control after onset: FAIL
    early = ok.copy(); early[10] *= 1 + 5e-12; ra = acc.curve_rule(early, J, C)             # gap above round-off before onset: FAIL
    assert ra['passed'] is False and ra['epochs_failing_a'] == [10]
    quiet = acc.curve_rule(J * (1 + 1e-15), J, J)                                           # control never diverges: no onset
    assert quiet['passed'] is True and quiet['onset_epoch'] is None
    assert acc.curve_rule(ok[:49], J, C)['passed'] is False                                 # wrong epoch count
    nan = ok.copy(); nan[3, 0] = np.nan; assert acc.curve_rule(nan, J, C)['passed'] is False
    with pytest.raises(ValueError): acc.curve_rule(np.full((E, 2), np.nan), np.full((E, 2), np.nan), np.full((E, 2), np.inf))
    assert acc.CURVE_TOL == 1e-12 and acc.CTRL_RATIO == 10.0
