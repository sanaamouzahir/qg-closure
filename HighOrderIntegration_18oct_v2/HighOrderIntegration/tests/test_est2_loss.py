"""ML-2b (19 Oct): the asymmetric estimator loss is an OPTION. (1) The default path (no under_weight) is bit-identical to the
pre-patch v2 code: a verbatim copy of the 19 Oct make_step / make_sse loss is stepped side by side with the patched default
and every parameter, Adam moment and loss must be equal bit for bit; fit() without the option equals fit(under_weight=None).
(2) under_weight=1 equals the MSE bit for bit; under_weight=3 weights exactly the d < 0 elements by 3. (3) The trainer CLI
defaults to mse (under_weight None, no manifest key). (4) The est2 arms = their base arms with only est_model changed
(R17-aware). (5) Calibration targets = build()'s and the numbers equal evaluate.py's (L004); the calibration, T7 and
gate-3 rules on synthetic inputs."""
import os, numpy as np, pytest
try:
    import jax  # noqa: F401
    from HighOrderIntegration.ml import models_jax as mj
    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False

def _skip():
    if HAVE_JAX: return False
    if hasattr(pytest, 'skip'): pytest.skip('jax not installed')
    return True

def _ref_step(spec, b1=0.9, b2=0.999, eps=1e-8, wd=1e-6):
    """verbatim copy of models_jax.make_step at 673d8444 (the v2 trainer)"""
    jnp = mj.jnp
    def loss_fn(params, xb, yb):
        d = mj.forward(params, xb, spec) - yb
        return jnp.mean(d * d)
    @jax.jit
    def step(params, m, v, t, lr, xb, yb):
        loss, g = jax.value_and_grad(loss_fn)(params, xb, yb)
        new_p, new_m, new_v = [], [], []
        for p, gi, mi, vi in zip(params, g, m, v):
            gi = gi + wd * p
            mi = b1 * mi + (1 - b1) * gi; vi = b2 * vi + (1 - b2) * gi * gi
            mh = mi / (1 - b1 ** t); vh = vi / (1 - b2 ** t)
            new_p.append(p - lr * mh / (jnp.sqrt(vh) + eps)); new_m.append(mi); new_v.append(vi)
        return new_p, new_m, new_v, loss
    return step

def _data(rng, n=300):
    X = rng.standard_normal((n, 9)); Y = np.tanh(X[:, :1] - 0.5 * X[:, 1:2]) - 0.3      # targets of both signs about the net
    return X, Y

def _run(step, spec, X, Y, steps=25, seed=0):
    p = mj.to_device(mj.init(spec, np.random.default_rng(seed))); st = mj.adam_init(p); m, v = st['m'], st['v']; L = []
    rng = np.random.default_rng(1)
    for t in range(1, steps + 1):
        idx = rng.permutation(len(X))[:64]
        p, m, v, loss = step(p, m, v, mj.jnp.float64(t), mj.jnp.float64(2e-3), mj.jnp.asarray(X[idx]), mj.jnp.asarray(Y[idx])); L.append(float(loss))
    return mj.to_numpy(p), mj.to_numpy(m), mj.to_numpy(v), L

def _equal(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b)) and len(a) == len(b)

def test_default_step_bit_identical_to_v2():
    if _skip(): return
    spec = mj.arch('estimator'); X, Y = _data(np.random.default_rng(0))
    ref = _run(_ref_step(spec), spec, X, Y); new = _run(mj.make_step(spec), spec, X, Y); none = _run(mj.make_step(spec, under_weight=None), spec, X, Y)
    for r in (new, none):
        assert _equal(ref[0], r[0]) and _equal(ref[1], r[1]) and _equal(ref[2], r[2]) and ref[3] == r[3]

def test_default_fit_and_sse_bit_identical():
    if _skip(): return
    spec = mj.arch('estimator'); X, Y = _data(np.random.default_rng(2)); Xv, Yv = _data(np.random.default_rng(3), 100)
    p0 = mj.init(spec, np.random.default_rng(0))
    a, ia = mj.fit(p0, spec, [(X, Y)], [(Xv, Yv)], np.random.default_rng(0), 64, epochs=4, patience=None)
    b, ib = mj.fit(p0, spec, [(X, Y)], [(Xv, Yv)], np.random.default_rng(0), 64, epochs=4, patience=None, under_weight=None)
    assert _equal(a, b) and ia['history'] == ib['history']
    P = mj.to_device(p0); x, y = mj.jnp.asarray(Xv), mj.jnp.asarray(Yv)
    d = np.asarray(mj.forward(P, x, spec)) - Yv
    assert np.isclose(float(mj.make_sse(spec)(P, x, y)), np.sum(d * d), rtol=1e-13)
    assert float(mj.make_sse(spec)(P, x, y)) == float(mj.make_sse(spec, under_weight=None)(P, x, y)) == float(mj.make_sse(spec, under_weight=1.0)(P, x, y))

def test_asym_weight_one_is_mse_and_three_weights_underestimates():
    if _skip(): return
    spec = mj.arch('estimator'); X, Y = _data(np.random.default_rng(4))
    mse = _run(mj.make_step(spec), spec, X, Y, steps=10); w1 = _run(mj.make_step(spec, under_weight=1.0), spec, X, Y, steps=10)
    assert _equal(mse[0], w1[0]) and mse[3] == w1[3]
    d = mj.jnp.asarray(np.array([-2.0, -0.5, 0.0, 0.5, 2.0]))
    assert np.array_equal(np.asarray(mj._asym_sq(d, 3.0)), np.array([12.0, 0.75, 0.0, 0.25, 4.0]))
    P = mj.to_device(mj.init(spec, np.random.default_rng(0))); x, y = mj.jnp.asarray(X), mj.jnp.asarray(Y)
    r = np.asarray(mj.forward(P, x, spec)) - Y; want = np.sum(np.where(r < 0, 3.0, 1.0) * r * r)
    assert np.isclose(float(mj.make_sse(spec, under_weight=3.0)(P, x, y)), want, rtol=1e-13)
    w3 = _run(mj.make_step(spec, under_weight=3.0), spec, X, Y, steps=10)
    assert not _equal(mse[0], w3[0])                                   # the option does change training

def test_trainer_cli_defaults_to_mse():
    from HighOrderIntegration.ml.training import train_estimator_jax as te
    kw = te._cli(['estimator3_x'])
    assert kw['loss'] == 'mse' and te.loss_under_weight(kw['loss'], kw['under_weight']) is None
    kw = te._cli(['estimator3_x', '--loss', 'asym'])
    assert te.loss_under_weight(kw['loss'], kw['under_weight']) == 3.0
    assert te.loss_under_weight('asym', '2.5') == 2.5
    for bad in (('huber', 3.0), ('asym', 0.0), ('asym', float('nan'))):
        with pytest.raises(SystemExit): te.loss_under_weight(*bad)


def _arm_kwargs(*names):
    from HighOrderIntegration.integrators import registry as R
    seen = {}
    def stub(p, **kw): seen['kw'] = dict(kw); return kw
    old = R.RHEM3; R.RHEM3 = stub
    try:
        out = []
        for k in names: R.REGISTRY[k](None); out.append(seen.pop('kw'))
        return out
    finally: R.RHEM3 = old

def test_est2_arms_change_only_the_estimator():
    """each est2 key = its base arm with ONLY est_model changed. The one-change base of SANAA5-ML-est2 is the v2-net arm
    SANAA5-ML-v2 (the est2 estimator is trained on the v2 ensemble); the quintic pair's base is SANAA5-mlEst. Once the
    R17 arms are live (SANAA5-num exists, integrator 20 Oct), SANAA5-ML-v2 must be R17's SANAA5-ML with only the two
    net names changed, so every est2 key differs from an R17 arm only in its nets."""
    from HighOrderIntegration.integrators.registry import REGISTRY
    r17 = 'SANAA5-num' in REGISTRY
    est2, tw2, twv2, v2, mlest = _arm_kwargs('SANAA5-ML-est2', 'SANAA5-mlEst-est2', 'SANAA5-mlEst-v2', 'SANAA5-ML-v2', 'SANAA5-mlEst')
    assert est2.pop('est_model') == tw2.pop('est_model') == 'estimator3_v2est2' and twv2.pop('est_model') == 'estimator3_v2'
    assert v2.pop('est_model') == 'estimator3_v2'; mlest.pop('est_model')
    assert est2 == v2 and tw2 == twv2 == mlest and tw2['pred'] == 'quintic'
    ml, = _arm_kwargs('SANAA5-ML')
    if r17:          # R17's SANAA5-ML = SANAA5-ML-v2 up to the net names (est_model, pred_model)
        assert {k: v for k, v in ml.items() if k not in ('est_model', 'pred_model')} == {k: v for k, v in v2.items() if k != 'pred_model'}
        assert v2['pred_model'] == 'v2'
    else:            # the frozen entries at the base commit, unchanged by this patch
        assert ml == dict(solver='hybrid', est='ml', est_model='estimator3', pred='ml3', pred_model='small_h3', L_at='iterate', est_check=32, first_step='estimate', E1=0.2)

def _smoke_records():
    from HighOrderIntegration.equations import FAMILIES
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.integrators.linear.solvers import KrylovRational
    recs = []
    for Nt in (16, 24):
        eq = FAMILIES['F1'](M=64); rec = []; s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec)
        s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp')
        for r in rec: r.setdefault('kind', 'F1'); r.setdefault('N', Nt)
        recs += rec
    recs[0] = dict(recs[0], e_sharp=float('nan'))                                             # skipped by both paths
    return recs

def test_calibration_matches_evaluate_and_build():
    """L004: the calibration's targets are build()'s; its rms / max / count / skipped equal evaluate.py's per cell"""
    from HighOrderIntegration.ml.validation import est_calibration as C, evaluate as E
    from HighOrderIntegration.ml.training.train_estimator import build
    from HighOrderIntegration import paths
    if not os.path.exists(paths.model_path('estimator3')):
        if hasattr(pytest, 'skip'): pytest.skip('models/estimator3 not present')
        return
    recs = _smoke_records(); ev = E.evaluate_estimator('estimator3', recs); lr = C.log_ratios('estimator3', recs)
    assert set(ev) == set(lr) and len(ev) == 2
    for k, (r, y, sk) in lr.items():
        X, Y = build([q for q in recs if E._key(q) == k], ewom=0.3)
        assert np.array_equal(y, Y[:, 0])
        s = C.summarise(r, y, sk); rms, mx, n, skipped = ev[k]
        assert n == s['count'] and skipped == s['skipped'] and np.isclose(rms, s['rms_log'], rtol=1e-12, atol=0) and np.isclose(mx, s['max_log'], rtol=1e-12, atol=0)
    assert sum(v[3] for v in ev.values()) == 1
    # the one place the two paths differ: build() drops a record with e_bound <= 0 (the trainer's filter); evaluate.py
    # recomputes e_bound from the features and keeps it. The calibration follows the trainer (L004).
    bad = [dict(recs[1], e_bound=0.0)] + recs[2:]; k = E._key(recs[1])
    assert C.log_ratios('estimator3', bad)[k][2] == E.evaluate_estimator('estimator3', bad)[k][3] + 1
    rows = C.calibration(['estimator3', 'estimator3_clean'], recs, base='estimator3')
    assert all(r['calib_ok__estimator3'] for r in rows if r['estimator'] == 'estimator3_clean')       # identical weights pass

def test_calibration_summary_and_rule():
    from HighOrderIntegration.ml.validation.est_calibration import summarise, calib_rule
    r = np.array([-1.0, -0.2, 0.0, 0.5]); y = np.array([0.1, -1.0, -2.0, -0.5])
    s = summarise(r, y, 2)
    assert s['under_rate'] == 0.5 and s['worst_under'] == -1.0 and s['worst_over'] == 0.5 and s['max_log'] == 1.0
    assert s['bound_under'] == 0.25 and s['count'] == 4 and s['skipped'] == 2 and np.isclose(s['rms_log'], np.sqrt(1.29 / 4))
    assert summarise(np.array([0.3]), np.array([-1.0]), 0)['worst_under'] == 0.0
    assert np.isnan(summarise(np.array([]), np.array([]), 3)['rms_log'])
    b = dict(under_rate=0.5, worst_under=-0.4, rms_log=0.1)
    assert calib_rule(dict(under_rate=0.2, worst_under=-0.3, rms_log=0.125), b) == (True, '')
    assert calib_rule(dict(under_rate=0.6, worst_under=-0.5, rms_log=0.13), b) == (False, 'under_rate;worst_under;rms>1.25x')
    assert calib_rule(dict(under_rate=float('nan'), worst_under=0.0, rms_log=0.1), b)[0] is False

def _row(s, x, ns, nr, err, c1=1.0, c3=1.0, mode='tol', nn=None, M='128'):
    d = dict(scheme=s, family='F1', M=M, spec='F1:M=128', nsteps=str(ns), nrej=str(nr), err=str(err), cost='1', cost1d=str(c1), cost3d=str(c3), stable='True', label=f'{s}{x}')
    if mode == 'tol': d['tol'] = str(x)
    else: d.update(Nt=str(x), N=str(x), nnewton=str(nn))
    return d

def test_t7_table_and_rule():
    from HighOrderIntegration.ml.validation.t7_est_compare import table, to_markdown
    A, B = 'SANAA5-ML-est2', 'SANAA5-ML-v2'
    rows = [_row(A, 1e-4, 100, 2, 5e-5, 0.9, 1.0), _row(B, 1e-4, 98, 8, 2e-4, 1.0, 1.0),        # base missed, arm met; nrej 2 < 8
            _row(A, 1e-3, 50, 0, 5e-4), _row(B, 1e-3, 50, 0, 5e-4),                              # 0 vs 0 passes; ratio NaN
            _row(A, 1e-5, 50, 3, 5e-6), _row(B, 1e-5, 50, 3, 5e-6),                              # base >= 2 and not strictly fewer: fail
            _row(A, 1e-7, 50, 1, 5e-8, 1.06, 1.0), _row(B, 1e-7, 50, 1, 5e-8),                   # cost1d > 1.05: fail
            _row(A, 1e-8, 50, 1, 5e-8, 1.0, 1.06), _row(B, 1e-8, 50, 1, 2e-8),                   # worse miss + cost3d: fail
            _row(B, 1e-6, 300, 9, 1e-6), _row('ARK3', 1e-4, 1, 1, 1), _row(A, 1e-9, 1, 1, 1, M='nan')]
    out, bad = table(rows, A, [B, 'SANAA5-num'])
    a = {r['tol']: r for r in out if r['scheme'] == A}
    assert a[1e-4][f'pass__{B}'] and a[1e-4][f'nrej_ratio__{B}'] == 0.25 and a[1e-4][f'nrej__{B}'] == 8 and a[1e-4]['err_over_tol'] == 0.5
    assert 'SANAA5-num' in a[1e-4]['missing'] and 'pass__SANAA5-num' not in a[1e-4]
    assert a[1e-3][f'pass__{B}'] and np.isnan(a[1e-3][f'nrej_ratio__{B}']) and a[1e-3][f'nrej__{B}'] == 0
    assert not a[1e-5][f'pass__{B}'] and 'nrej not <' in a[1e-5][f'why__{B}']
    assert not a[1e-7][f'pass__{B}'] and 'cost1d' in a[1e-7][f'why__{B}']
    assert not a[1e-8][f'pass__{B}'] and 'worse miss' in a[1e-8][f'why__{B}'] and 'cost3d' in a[1e-8][f'why__{B}']
    assert A in a[1e-6]['missing'] and f'pass__{B}' not in a[1e-6]                              # never dropped silently
    assert not any(r['scheme'] == 'ARK3' for r in out) and len(bad) == 1 and bad[0]['scheme'] == A
    md = to_markdown(out, bad, 'T7', A, [B, 'SANAA5-num'])
    assert 'cost3d' in md and f'pass__{B}' in md and 'Unusable rows' in md

def test_gate3_table():
    from HighOrderIntegration.ml.validation.t7_est_compare import table, to_markdown
    A, B = 'SANAA5-ML-est2', 'SANAA5-ML-v2'
    rows = [_row(A, 64, 64, 0, 2e-4, mode='g', nn=60), _row(B, 64, 64, 0, 1e-4, mode='g', nn=66),
            _row(A, 16, 16, 0, 5e-3, mode='g', nn=16), _row(B, 16, 16, 0, 4e-3, mode='g', nn=16),
            _row(A, 128, 128, 0, 1e-6, mode='g', nn=128), _row(B, 128, 128, 0, 2e-6, mode='g', nn=130)]
    out, bad = table(rows, A, [B], mode='gate3')
    a = {r['Nt']: r for r in out if r['scheme'] == A}
    assert not a[64][f'gate3__{B}'] and a[16][f'gate3__{B}'] and a[128][f'gate3__{B}']           # 16: base err >= 1e-3, not gated
    assert np.isclose(a[64][f'passes_ratio__{B}'], (60 / 64) / (66 / 64)) and a[64]['passes_per_step'] == 60 / 64
    assert 'gate-3' in to_markdown(out, bad, 'T0campaign', A, [B], 'gate3')
