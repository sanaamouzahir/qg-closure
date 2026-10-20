"""ML-3 (round 2) lane: the remainder-tangent net (J - L) f in Ndot. Everything is OFF by default:
  * default runs are bit-identical with and without the ndot pass record (the record is uncounted and copies only);
  * no existing registry entry sets ndot; SANAA5-ML-ndot is the one new key;
  * the target: (J - L) f = 0 to round-off on F1/F2 (mode 'zero'), and the NdotNet class holds F3, F4, F6 exactly;
  * numpy NdotNet == models_jax 'bil' forward; save -> from_file round trip;
  * the arm with the exact-weight net reproduces SANAA5-ML's state with fewer tangents;
  * the generator's --ndot writes ndot.npz under a data_ndot root only, and records.npz is unchanged."""
import os, tempfile, shutil, hashlib, numpy as np
from HighOrderIntegration import paths
from HighOrderIntegration.ml.training import splits, datasets
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.solvers import KrylovRational
from HighOrderIntegration.ml.features import ndot_inputs, ndot_target, ndot_mode, NDOT_CHANNELS
from HighOrderIntegration.ml.models import NdotNet

F3 = ('F3', dict(M=48, case='steep', mean=1.15, amp=0.85, steep=2.8, kappa0=0.25, n_exp=1.0), 8)
CASES = [('F1', dict(M=48, S=45.0, tau=0.045, width=0.42, kappa0=0.95, n_exp=3.0), 6), ('F2', dict(M=48, A=2.8, width=0.42, kappa0=0.95, n_exp=0.7), 6), F3,
         ('F4', dict(M=96, r=3.0, a=1.45, eps=0.07, kappa0=0.07, n_exp=1.0, T=2.0), 24), ('F6', dict(M=48, A=1.0, nu=0.5, b=0.5, kappa0=0.05, n_exp=1.0), 6)]

def _run(scheme, fam, kw, Nt, **extra):
    eq = splits.make_equation(fam, kw); rec = []; s = REGISTRY[scheme](eq, backend=KrylovRational, record=rec, **extra)
    u = s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp'); return eq, s, u, rec

def _digest(s, u, rec):
    h = hashlib.sha256(np.ascontiguousarray(u).tobytes()); h.update(repr(s.c).encode())
    for r in rec:
        for k in datasets.RECORD_KEYS:
            if k in r: h.update(np.ascontiguousarray(np.asarray(r[k], dtype=float)).tobytes())
    return h.hexdigest()

def test_record_ndot_is_bit_identical():
    for fam, kw, Nt in (F3, CASES[0]):
        _, s0, u0, r0 = _run('rHEM3', fam, kw, Nt); _, s1, u1, r1 = _run('rHEM3', fam, kw, Nt, record_ndot=True)
        assert _digest(s0, u0, r0) == _digest(s1, u1, r1)
        assert all('ndot_passes' not in r for r in r0) and sum(len(r['ndot_passes']) for r in r1) > 0

def test_default_entries_have_ndot_off():
    eq = splits.make_equation(*F3[:2])
    for name in ('rHEM3', 'rHEM3-quintic', 'SANAA5-ML', 'SANAA5-noML', 'SANAA5-mlEst', 'SANAA5-num', 'SANAA5-mlPred', 'SANAA5-ML-only'):
        s = REGISTRY[name](eq, backend=KrylovRational); assert s._ndot_on is False and s._ndot is None and 'ndot' not in s.opts
    eq1 = splits.make_equation(*CASES[0][:2]); s = REGISTRY['SANAA5-ML-ndot'](eq1, backend=KrylovRational)     # F1: mode 'zero', no file needed
    assert s.opts['ndot'] == 'ml' and s.ndot_mode == 'zero' and s._ndot is None
    s5 = REGISTRY['SANAA5-ML-ndot'](splits.make_equation('F5', dict(M=32)), backend=KrylovRational)          # F5 excluded: exact tangent
    assert s5.ndot_mode == 'exact' and s5._ndot_on is False and s5._ndot is None

def test_target_zero_on_conduction_and_exact_class_elsewhere():
    net = NdotNet.exact_remainder()
    for fam, kw, Nt in CASES:
        eq, s, u, rec = _run('rHEM3', fam, kw, Nt, record_ndot=True); P = [q for r in rec for q in r['ndot_passes']]; assert P
        for q in P:
            tg = ndot_target(q); assert q['Lfresh'] == 1
            if ndot_mode(eq) == 'zero': assert np.linalg.norm(tg) <= 1e-12 * max(np.linalg.norm(q['Jf']), 1.0)
            else:
                x, so, _ = ndot_inputs(eq, q['u'], q['f'], q['t'], q['kappa'], net.meta['channels'])
                assert np.linalg.norm(so * net.forward(x[None])[0, 0] - tg) <= 1e-12 * np.linalg.norm(tg), fam

def test_numpy_jax_bil_forward_and_roundtrip():
    try:
        from HighOrderIntegration.ml import models_jax as mj
    except ImportError: return              # system python without jax (as test_models_jax)
    rng = np.random.default_rng(3); x = rng.standard_normal((5, 4, 40))
    for A, B in ((None, None), ((1, 2, 3), (0,))):          # every channel in both factors; the routed default (42 MACs/pt)
        spec = mj.bil(4, 3, 1, 7, 3, A, B); ps = mj.init(spec, rng); net = NdotNet(4, 3, 1, 7, 3, a_ch=A, b_ch=B)
        for p, q in zip(net.params(), ps): p[...] = q
        yj = np.asarray(mj.forward(mj.to_device(ps), mj.jnp.asarray(x), spec)); assert np.max(np.abs(yj - net.forward(x))) <= 1e-12 * max(1.0, np.abs(yj).max())
        assert mj.macs(spec) == net.macs_per_point() and [tuple(p.shape) for p in ps] == mj.shapes(spec)
        d = tempfile.mkdtemp()
        try:
            f = os.path.join(d, 'weights.pkl'); mj.save(f, ps, dict(arch=net.arch(), channels=list(NDOT_CHANNELS), macs_per_point=mj.macs(spec)), spec)
            n2 = NdotNet.from_file(f); assert np.array_equal(n2.forward(x), net.forward(x))
        finally: shutil.rmtree(d, ignore_errors=True)
    assert NdotNet.exact_remainder().macs_per_point() == 42 and mj.macs(mj.bil(4, 3, 1, 7, 3, (1, 2, 3), (0,))) == 42

def test_arm_with_exact_net_matches_sanaa5_ml():
    d = tempfile.mkdtemp()
    try:
        f = os.path.join(d, 'weights.pkl'); net = NdotNet.exact_remainder(); net.save(f, net.meta)
        fam, kw, Nt = 'F3', dict(M=64, case='smooth', kappa0=0.2), 16
        _, s0, u0, _ = _run('SANAA5-ML', fam, kw, Nt); _, s1, u1, _ = _run('SANAA5-ML-ndot', fam, kw, Nt, ndot_path=f)
        assert s1.ndot_mode == 'stencil' and np.linalg.norm(u1 - u0) <= 1e-9 * np.linalg.norm(u0)
        assert s1.c.nJ < s0.c.nJ and s1.c.nMAC > s0.c.nMAC and s1.c.nnewton == s0.c.nnewton
        _, z0, w0, _ = _run('SANAA5-ML', 'F1', dict(M=64), 16); _, z1, w1, _ = _run('SANAA5-ML-ndot', 'F1', dict(M=64), 16)   # mode 'zero'
        assert z1.ndot_mode == 'zero' and np.linalg.norm(w1 - w0) <= 1e-9 * np.linalg.norm(w0) and z1.c.nJ < z0.c.nJ and z1.c.nMAC == z0.c.nMAC
    finally: shutil.rmtree(d, ignore_errors=True)

def test_generator_ndot_root_and_unchanged_records():
    old = paths.DATA; base = tempfile.mkdtemp(); fam, kw, _ = F3
    try:
        paths.DATA = os.path.join(base, 'data')
        try: datasets.generate_setting(fam, kw, (8,), 'val', verbose=False, ndot=True); raise AssertionError('ndot accepted a non-ndot root')
        except ValueError: pass
        d0 = datasets.generate_setting(fam, kw, (8,), 'val', verbose=False)[0]
        paths.DATA = os.path.join(base, datasets.NDOT_ROOT_NAME); d1 = datasets.generate_setting(fam, kw, (8,), 'val', verbose=False, ndot=True)[0]
        z0, z1 = np.load(os.path.join(d0, 'records.npz')), np.load(os.path.join(d1, 'records.npz'))
        assert sorted(z0.files) == sorted(z1.files) and all(np.array_equal(z0[k], z1[k]) for k in z0.files)
        assert not os.path.exists(os.path.join(d0, 'ndot.npz'))
        import json; m = json.load(open(os.path.join(d1, 'meta.json'))); nd = np.load(os.path.join(d1, 'ndot.npz'))
        assert m['ndot']['npasses'] == nd['u'].shape[0] > 0 and nd['istep'].max() == m['nrecords'] - 1 and set(datasets.NDOT_KEYS) <= set(nd.files)
        c0 = json.load(open(os.path.join(d0, 'meta.json')))['counters']; c1 = dict(m['counters'])
        for c in (c0, c1):          # measured (wall, timers, measured weights), not counted
            for k in [k for k in c if k == 'wall' or k.startswith(('t_', 'w_')) and k != 'w_ft']: c.pop(k)
        assert c1 == c0
        from HighOrderIntegration.ml.validation import ndot_eval
        oldR = paths.RESULTS; paths.RESULTS = os.path.join(base, 'results')
        try: rows = ndot_eval.evaluate(NdotNet.exact_remainder(), 'val', ('F3',), role='val', name='t')
        finally: paths.RESULTS = oldR
        assert rows and rows[0]['eps_max'] <= 1e-12
    finally:
        paths.DATA = old; shutil.rmtree(base, ignore_errors=True)

def test_least_squares_fit_reaches_the_class_floor():
    """ml/training/ndot_als.py: from a random init, the least-squares sweeps fit passes of F3 + F4 + F6 to round-off (the
    Adam loop plateaus at eps_N ~ 5e-3), and held-out passes are predicted to round-off too. F6 on TWO grids: on one grid its
    single-mode velocity makes the lifted columns dependent (ndot_als docstring)"""
    from HighOrderIntegration.ml.training import ndot_als
    from HighOrderIntegration.ml.validation import ndot_eval
    def passes(fam, kw, Nt):
        _, _, _, rec = _run('rHEM3', fam, kw, Nt, record_ndot=True); P = [q for r in rec for q in r['ndot_passes']]
        arr = {k: np.stack([np.asarray(q[k]) for q in P]) for k in datasets.NDOT_KEYS}; arr['istep'] = np.zeros(len(P), dtype=int)
        X, Y, _ = ndot_eval.build(dict(family=fam, kwargs=kw), arr, list(NDOT_CHANNELS)); return X, Y[:, None, :]
    F6b = ('F6', dict(CASES[4][1], M=64), 6)
    tr = [passes(*CASES[2]), passes(*CASES[4]), passes(*F6b)]; F4 = passes(*CASES[3]); tr.append((F4[0][::2], F4[1][::2])); va = [(F4[0][1::2], F4[1][1::2])]
    rng = np.random.default_rng(0); net = NdotNet(4, 3, 1, 7, 3, rng=rng, a_ch=(1, 2, 3), b_ch=(0,)); spec = dict(C=3, ka=1, kb=7, kd=3, a_ch=(1, 2, 3), b_ch=(0,))
    ps, info = ndot_als.refine(net.params(), spec, tr, va, sweeps=2)
    scale = np.mean([np.mean(Y ** 2) for _, Y in tr + va])
    assert info['best_val'] <= 1e-20 * scale and min(h[0] for h in info['history']) <= 1e-20 * scale, (info['history'], info['kept_blocks'])
    assert all(b[0] >= a[0] for a, b in zip(info['history'][1:], info['history'][:-1]))          # monotone in the train objective


# ---- the analytic arm (supervisor default R19, 20 Oct): SANAA5-ndotA, SANAA5-num-ndotA ----
def test_analytic_remainder_tangent_is_exact_and_guarded():
    from HighOrderIntegration.integrators.sanaa.remainder import remainder_tangent, ndot_mode as rmode
    for fam, kw, Nt in CASES[2:]:
        eq, s, u, rec = _run('rHEM3', fam, kw, Nt, record_ndot=True); assert rmode(eq) == 'stencil'
        for q in (q for r in rec for q in r['ndot_passes']):
            tg = ndot_target(q); assert np.linalg.norm(remainder_tangent(eq, q['u'], q['f'], q['t']) - tg) <= 1e-12 * np.linalg.norm(tg), fam
    for fam, kw in (('F3', dict(M=48, case='smooth', conv='cen4')), ('F6', dict(M=48, conv='cen4')), ('F5', dict(M=32)), ('F1', dict(M=48, Lvar='frozen'))):
        eq = splits.make_equation(fam, kw); assert rmode(eq) == 'exact' and ndot_mode(eq) == 'exact', (fam, kw)       # T4 cen4 / F5 / inexact L
        s = REGISTRY['SANAA5-ndotA'](eq, backend=KrylovRational); assert s._ndot_on is False

def test_analytic_arms_match_and_count():
    from HighOrderIntegration.benchmark.cost import reprice, PRICES
    for base, arm, fam, kw in (('SANAA5-ML', 'SANAA5-ndotA', 'F3', dict(M=64, case='smooth', kappa0=0.2)), ('SANAA5-num', 'SANAA5-num-ndotA', 'F6', dict(M=64, A=1.0, nu=0.5, b=0.5, kappa0=0.05, n_exp=1.0)),
                               ('SANAA5-num', 'SANAA5-num-ndotA', 'F1', dict(M=64))):
        eq, s0, u0, _ = _run(base, fam, kw, 16); _, s1, u1, _ = _run(arm, fam, kw, 16)
        assert np.linalg.norm(u1 - u0) <= 1e-9 * np.linalg.norm(u0) and s1.c.nJ < s0.c.nJ and s1.c.nnewton == s0.c.nnewton and s0.c.nJrem == 0
        assert (s1.c.nJrem > 0) == (fam != 'F1') and s1.c.nJrem + s1.c.nJ == s0.c.nJ or fam == 'F1'
        for k in PRICES:
            c0, c1 = reprice(s0.c.row(eq.n), PRICES[k]), reprice(s1.c.row(eq.n), PRICES[k]); assert np.isfinite(c1) and np.isfinite(c0)
            if fam == 'F1': assert c1 < c0                         # zero mode: strictly fewer primitives in every currency
