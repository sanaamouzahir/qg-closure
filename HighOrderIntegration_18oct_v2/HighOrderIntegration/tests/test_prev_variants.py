"""F3 predictor variants (Sanaa 20 Oct): predictor3_v2_yscaled (target y' = (u1 - u_Q)/e_b,prev) and predictor3_v2_hinge (loss
max(0, ||u_ML - u1|| / (0.1 e_prev) - 1)^2 + lam MSE). Checks:
  1. the previous-record lookup on a fixture: run order and run id from the records, a gap (redone step) breaks the link,
     the first record of every run has none, two runs whose times chain are NEVER linked, e_sharp <= 0 is missing;
  2. defaults unchanged: iter_records / load_for_training without prev_link yield exactly the earlier records; build() without
     a variant is the v2 target bit for bit; make_step / make_sse / group_mse / fit with hinge_lambda=None are the earlier
     code path (the golden R20a test covers the default fit against 673d8444 bytes);
  3. the targets: yscaled y' e_b,prev + u_Q == u1; hinge row 0 == the v2 target bitwise, row 1 = s_Q / (0.1 e_prev);
  4. the trainer's exclusion of records without a previous record, counted per (family, M, Nt), train AND val;
  5. the hinge loss equals its numpy formula; zero residual gives a finite gradient; a short hinge fit runs;
  6. inference: prev_eval uses u_Q + e_b,prev CNN for a yscaled net and u_Q + s_Q CNN otherwise; evaluate.py and rhem3 refuse a
     yscaled net; prev_eval's population = records with a previous record, counted."""
import os, math, shutil, tempfile, contextlib, json, numpy as np
import pytest
from HighOrderIntegration import paths
from HighOrderIntegration.ml.training import datasets
from HighOrderIntegration.ml.training.train_predictor import build, HINGE_TOL_FACTOR
from HighOrderIntegration.ml.features import quintic_u, pred_channels3
from HighOrderIntegration.ml.models import Net, Conv1dP
from HighOrderIntegration.io.records import write_records

try:
    import jax  # noqa: F401
    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False
needs_jax = pytest.mark.skipif(not HAVE_JAX, reason='jax not installed')

@contextlib.contextmanager
def _roots():
    tmp = tempfile.mkdtemp(prefix='hoi_prev_'); old = (paths.DATA, paths.DATA_LEGACY, paths.MODELS)
    paths.DATA, paths.DATA_LEGACY, paths.MODELS = os.path.join(tmp, 'data'), os.path.join(tmp, 'data_legacy'), os.path.join(tmp, 'models')
    try: yield tmp
    finally: paths.DATA, paths.DATA_LEGACY, paths.MODELS = old; shutil.rmtree(tmp, ignore_errors=True)

N = 16; H = 0.01

def _rec(t, rng, es, eb):
    un = 1.0 + 0.1 * rng.standard_normal(N); um = un - 0.01 * rng.standard_normal(N); uq = um - 0.01 * rng.standard_normal(N)
    r = dict(h=H, t=t, un=un, um=um, uq=uq, fn=0.1 * rng.standard_normal(N), fm=0.1 * rng.standard_normal(N), fq=0.1 * rng.standard_normal(N),
             uP=un + 0.004 * rng.standard_normal(N), u1=un + 0.003 * rng.standard_normal(N), alpha=rng.standard_normal(N), e_sharp=es, e_bound=eb,
             kappa=1.0 + 0.1 * rng.random(N), upp=rng.standard_normal(N), dx=2 * np.pi / N, ncorr=0)
    return r

def _write_run(split, label, steps, seed, Nt=8, family='F1'):
    """steps: list of (step index j, e_sharp, e_bound); t = j h. Returns the records as written."""
    rng = np.random.default_rng(seed); recs = [_rec(j * H, rng, es, eb) for j, es, eb in steps]
    d = os.path.join(paths.data_dir(split, family), label)
    write_records(d, recs, dict(label=label, split=split, family=family, M=N, Nt=Nt, finished=True, nrecords=len(recs),
                                record_fields=dict(kind=family, N=Nt, label=label)))
    return recs

def _fixture(split='train'):
    """run a: steps 3,4,5, (6 redone: no record), 7, 8; e_sharp of step 4 = 0 (missing). run b: steps 9,10,11 — its first
    time chains onto run a's last record (t + h), which must NOT link across runs."""
    A = _write_run(split, 'F1_fake__N16_Nt8_a', [(3, 1e-5, 2e-5), (4, 0.0, 3e-5), (5, 4e-5, 5e-5), (7, 6e-5, 7e-5), (8, 8e-5, 9e-5)], 1)
    B = _write_run(split, 'F1_fake__N16_Nt8_b', [(9, 1e-4, 2e-4), (10, 3e-4, 4e-4), (11, 5e-4, 6e-4)], 2)
    return A, B

def _nan_eq(a, b): return (math.isnan(a) and math.isnan(b)) or a == b

# ---- 1. previous-record lookup ----
def test_prev_link_fixture():
    with _roots():
        _fixture()
        R = list(datasets.iter_records('train', clean_records=False, prev_link=True))
        got = [(r['label'][-1], r['_idx'], r['_k'], r['_eprev'], r['_ebprev']) for r in R]
        nan = math.nan
        exp = [('a', 0, 0, nan, nan), ('a', 1, 1, 1e-5, 2e-5), ('a', 2, 2, nan, 3e-5),      # e_sharp 0 of the predecessor: missing
               ('a', 3, 3, nan, nan),                                                        # gap (step 6 redone): no link
               ('a', 4, 4, 6e-5, 7e-5),
               ('b', 0, 0, nan, nan),                                                        # never linked to run a's last record
               ('b', 1, 1, 1e-4, 2e-4), ('b', 2, 2, 3e-4, 4e-4)]
        assert len(got) == len(exp)
        for g, e in zip(got, exp): assert g[:3] == e[:3] and _nan_eq(g[3], e[3]) and _nan_eq(g[4], e[4]), (g, e)

def test_prev_link_is_raw_order_with_select_and_clean():
    """the link is computed on the raw run order before select / clean: a subsample keeps the true predecessor"""
    with _roots():
        _fixture(); d = os.path.join(paths.data_dir('train', 'F1'), 'F1_fake__N16_Nt8_a')
        R = list(datasets.iter_records('train', select={d: {4}}, prev_link=True))
        assert len(R) == 1 and R[0]['_idx'] == 4 and R[0]['_ebprev'] == 7e-5 and R[0]['_eprev'] == 6e-5

# ---- 2. defaults unchanged ----
def test_default_iter_records_unchanged():
    with _roots():
        _fixture()
        D = list(datasets.iter_records('train', clean_records=False)); P = list(datasets.iter_records('train', clean_records=False, prev_link=True))
        assert len(D) == len(P)
        for d, p in zip(D, P):
            assert not ({'_eprev', '_ebprev', '_k'} & set(d)) and set(p) - set(d) == {'_k', '_eprev', '_ebprev'}
            for k in d: assert (np.array_equal(d[k], p[k]) if isinstance(d[k], np.ndarray) else d[k] == p[k]), k
        s, i, b = datasets.load_for_training('train'); L = list(s); assert all('_ebprev' not in r for r in L) and len(L) == len(D)

def test_build_default_bit_identical():
    with _roots():
        _fixture(); R = list(datasets.iter_records('train', clean_records=False, prev_link=True))
        X0, Y0 = build(R); X1, Y1 = build(R, variant=None)
        assert all(np.array_equal(a, b) for a, b in zip(X0, X1)) and all(np.array_equal(a, b) for a, b in zip(Y0, Y1))
        for r, x, y in zip(R, X0, Y0):          # the v2 formula, written out
            ch, sQ = pred_channels3(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], r['h'], r['kappa'], r['dx'])
            uQ = quintic_u(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], r['h'])
            assert np.array_equal(x, ch) and np.array_equal(y, ((r['u1'] - uQ) / sQ)[None, :])

# ---- 3. the variant targets ----
def test_variant_targets():
    with _roots():
        _fixture(); R = [r for r in datasets.iter_records('train', clean_records=False, prev_link=True) if np.isfinite(r['_ebprev']) and np.isfinite(r['_eprev'])]
        Xv, Yv = build(R); Xs, Ys = build(R, variant='yscaled'); Xh, Yh = build(R, variant='hinge')
        for r, xv, yv, xs, ys, xh, yh in zip(R, Xv, Yv, Xs, Ys, Xh, Yh):
            assert np.array_equal(xs, xv) and np.array_equal(xh, xv)                       # inputs = v2's 10 channels
            uQ = quintic_u(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], r['h']); _, sQ = pred_channels3(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], r['h'], r['kappa'], r['dx'])
            assert ys.shape == (1, N) and np.allclose(uQ + r['_ebprev'] * ys[0], r['u1'], rtol=0, atol=1e-14)
            assert yh.shape == (2, N) and np.array_equal(yh[:1], yv) and np.all(yh[1] == sQ / (HINGE_TOL_FACTOR * r['_eprev']))
        with pytest.raises(ValueError): build(R, variant='nope')

# ---- 4. trainer exclusion ----
@needs_jax
def test_load_groups_excludes_and_counts():
    from HighOrderIntegration.ml.training import train_predictor_jax as P
    with _roots():
        _fixture('train'); _fixture('val')
        for v, n_ex in (('yscaled', 3), ('hinge', 4)):          # yscaled: 3 unlinked; hinge: + the record after e_sharp = 0
            for split in ('train', 'val'):
                G, info, _ = P.load_groups(split, None, variant=v)
                assert info['n_prev_excluded'] == n_ex and info['prev_excluded'] == {'F1|M16|Nt8': n_ex} and info['n_fields'] == 8 - n_ex
                A, B = G[N]; assert A.shape == (8 - n_ex, 10, N) and B.shape == (8 - n_ex, 2 if v == 'hinge' else 1, N)
        G0, info0, _ = P.load_groups('train', None); assert 'n_prev_excluded' not in info0 and G0[N][0].shape[0] == 8
        with pytest.raises(SystemExit): P.load_groups('train', None, variant='yscaled', features='reg')
        with pytest.raises(SystemExit): P.load_groups('train', None, variant='bad')

@needs_jax
def test_resume_config_default_unchanged():
    from HighOrderIntegration.ml.training import train_predictor_jax as P
    c = P.resume_config('small', 'small', None, P.E_PREV_EST_DEFAULT, 'u1', 0)
    assert c == dict(size='small', arch='small', features=None, e_prev_est=None, target='u1', seed=0)
    assert P.resume_config('small', 'small', None, P.E_PREV_EST_DEFAULT, 'u1', 0, variant='hinge', hinge_lambda=1.0) == dict(c, variant='hinge', hinge_lambda=1.0)
    assert P._cli(['predictor3_x']).get('variant') is None
    assert P._cli(['predictor3_x', '--variant', 'hinge'])['hinge_lambda'] == 1.0

# ---- 5. the hinge loss ----
@needs_jax
def test_hinge_loss_matches_numpy_and_default_paths():
    import jax, jax.numpy as jnp
    from HighOrderIntegration.ml import models_jax as mj
    rng = np.random.default_rng(0); spec = mj.arch('small', 10); p = mj.init(spec, rng); P = mj.to_device(p)
    x = rng.standard_normal((5, 10, N)); y = rng.standard_normal((5, 1, N)) * 0.1; c = np.array([0.5, 2.0, 10.0, 100.0, 1e-3])
    Y2 = np.concatenate([y, np.broadcast_to(c[:, None, None], (5, 1, N))], axis=1); lam = 0.7
    out = np.asarray(mj.forward(P, jnp.asarray(x), spec)); d = out - y
    ref = np.maximum(0.0, c * np.sqrt((d ** 2).sum(axis=(1, 2))) - 1.0) ** 2 + lam * (d ** 2).mean(axis=(1, 2))
    got = np.asarray(mj._hinge_per_record(jnp.asarray(out), jnp.asarray(Y2), lam)); assert np.allclose(got, ref, rtol=1e-13, atol=0)
    sse = mj.make_sse(spec, hinge_lambda=lam); assert np.isclose(float(sse(P, jnp.asarray(x), jnp.asarray(Y2))), ref.sum(), rtol=1e-13)
    assert np.isclose(mj.group_mse(P, [(x, Y2)], sse, per_record=True)[0], ref.mean(), rtol=1e-13)
    # zero residual: value 0 (+0 MSE), finite gradient
    g = jax.grad(lambda o: jnp.sum(mj._hinge_per_record(o, jnp.asarray(np.concatenate([out, Y2[:, 1:]], axis=1)), lam)))(jnp.asarray(out))
    assert np.all(np.isfinite(np.asarray(g))) and np.all(np.asarray(g) == 0)
    # defaults: the MSE functions with hinge_lambda=None are the earlier ones
    s0, s1 = mj.make_sse(spec), mj.make_sse(spec, hinge_lambda=None)
    assert float(s0(P, jnp.asarray(x), jnp.asarray(y))) == float(s1(P, jnp.asarray(x), jnp.asarray(y))) == float(np.sum(d ** 2))
    assert mj.group_mse(P, [(x, y)], s0) == mj.group_mse(P, [(x, y)], s0, per_record=False)
    with pytest.raises(ValueError): mj.make_step(spec, under_weight=3.0, hinge_lambda=1.0)

@needs_jax
def test_fit_default_bitwise_and_hinge_runs():
    from HighOrderIntegration.ml import models_jax as mj
    rng = np.random.default_rng(1); spec = mj.arch('tiny2', 10); x = rng.standard_normal((40, 10, N)); y = 0.1 * rng.standard_normal((40, 1, N))
    G = [(x[:30], y[:30])]; V = [(x[30:], y[30:])]
    r = [mj.fit(mj.init(spec, np.random.default_rng(2)), spec, G, V, np.random.default_rng(3), 8, epochs=4, **kw) for kw in ({}, dict(hinge_lambda=None))]
    assert all(np.array_equal(a, b) for a, b in zip(r[0][0], r[1][0])) and r[0][1]['history'] == r[1][1]['history']
    c = np.full((40, 1, N), 5.0); Y2 = np.concatenate([y, c], axis=1)
    p, info = mj.fit(mj.init(spec, np.random.default_rng(2)), spec, [(x[:30], Y2[:30])], [(x[30:], Y2[30:])], np.random.default_rng(3), 8, epochs=6, hinge_lambda=1.0)
    h = info['history']; assert len(h) == 6 and all(np.isfinite(v) for t in h for v in t) and min(v for _, v in h) < h[0][1]

# ---- 6. inference and refusals ----
def _save_net(tag, meta_extra=None, seed=3):
    rng = np.random.default_rng(seed); net = Net([Conv1dP(10, 2, 3, rng), Conv1dP(2, 1, 3, rng, act='none')])
    for q in net.params(): q[...] = rng.standard_normal(q.shape) * 0.05
    os.makedirs(os.path.dirname(paths.model_path(f'predictor3_{tag}')), exist_ok=True)
    meta = dict(macs_per_point=net.macs_per_point(), arch='tiny2', version=3, channels=list(range(10))); meta.update(meta_extra or {})
    net.save(paths.model_path(f'predictor3_{tag}'), meta=meta); return net

def test_prev_eval_inference_population_and_refusals():
    from HighOrderIntegration.ml.validation import prev_eval, evaluate
    from HighOrderIntegration.integrators.sanaa import rhem3
    with _roots():
        _fixture('val'); netv = _save_net('v2d'); nets = _save_net('ysd', dict(variant='yscaled', target_scale='e_bound_prev'))
        R = prev_eval.read_records('val')
        _, mv = evaluate.load_net('predictor3_v2d'); _, ms = evaluate.load_net('predictor3_ysd')
        for r in R:
            if not np.isfinite(r['_ebprev']): continue
            ch, sQ = pred_channels3(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], r['h'], r['kappa'], r['dx'])
            uQ = quintic_u(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], r['h'])
            assert np.array_equal(prev_eval.u_ml(netv, mv, r)[0], uQ + sQ * netv.forward(ch[None])[0, 0])
            assert np.array_equal(prev_eval.u_ml(nets, ms, r)[0], uQ + r['_ebprev'] * nets.forward(ch[None])[0, 0])
        C = prev_eval.cells('predictor3_v2d', R); (k, c), = C.items()
        assert k == ('F1', 16, 8) and c['n'] + c['n_no_prev'] + c['n_prev_esharp0'] + c['skipped'] == 8 and c['n_no_prev'] == 3 and c['n_prev_esharp0'] == 1 and c['h'] == H
        assert c['ysc_abs_rms'] == prev_eval.cells('predictor3_ysd', R)[k]['ysc_abs_rms']          # net-independent column
        with pytest.raises(ValueError): evaluate.predictor_cells('predictor3_ysd', R)
        with pytest.raises(ValueError): rhem3._check_pred_net(paths.model_path('predictor3_ysd'), nets, dict(ms))
        rhem3._check_pred_net(paths.model_path('predictor3_v2d'), netv, dict(mv))                   # a v2-style net still passes
    assert math.isclose(prev_eval.slope_loglog([1e-2, 2e-2, 4e-2], [1e-12, 64e-12, 4096e-12]), 6.0, rel_tol=1e-12)
