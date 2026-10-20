"""stop_bound (Sanaa, 20 Oct): the correction stop test of rHEM3.
'q' (default): rate_k ||du_k|| <= theta e_prev, first pass rate = min(1, carried rate)  -- unchanged, bit for bit.
'exact': q/(1-q) ||du_k|| <= theta e_prev, q = min(0.9, rate_k) (the distance of the accepted iterate to the fixed point);
the SAME rate_k as 'q' (first pass min(1, carried rate), then the measured ratio). theta, floor and 60 passes unchanged.
Generator: --stop-bound / HOI_STOP_BOUND=exact, written only under a data root named data_qexact; records carry stop_bound
(0 / 1), rate_stop, stop_fac; meta carries stop_bound. Also: packed array tasks and the requeue-safe skip."""
import copy, hashlib, json, math, os, numpy as np, pytest
from HighOrderIntegration import paths
from HighOrderIntegration.equations import Heater1D, BurgersConduction1D
from HighOrderIntegration.integrators import REGISTRY
from HighOrderIntegration.integrators.linear.solvers import KrylovRational
from HighOrderIntegration.integrators.sanaa import rhem3
from HighOrderIntegration.integrators.sanaa.rhem3 import stop_factor, STOP_QCAP
from HighOrderIntegration.ml.training import datasets, splits

KEYS = ('h', 't', 'un', 'um', 'uq', 'fn', 'fm', 'fq', 'uP', 'u1', 'alpha', 'e_sharp', 'e_bound', 'kappa', 'upp', 'dx', 'ncorr', 'rate0', 'npass', 'nd1', 'e_prev_used', 'theta')

def _run(mk, Nt, **kw):
    eq = mk(); rec = []; s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec, **kw); u = s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp')
    return s, u, rec

def _digest(u, rec):
    h = hashlib.sha256()
    for r in rec:
        for k in KEYS: h.update(np.ascontiguousarray(np.asarray(r[k], dtype=float)).tobytes())
    h.update(np.ascontiguousarray(u).tobytes()); return h.hexdigest()

def _counts(s): return {k: v for k, v in s.c.as_dict().items() if k != 'wall' and not k.startswith('t_')}

HEAT = lambda: Heater1D(M=32)
BURG = lambda: BurgersConduction1D(M=64, kappa0=0.1, n_exp=1.0, mean=1.7, amp=0.6)

# ---------------------------------------------------------------- 1. the default path is unchanged
def test_default_equals_explicit_q():
    for mk, Nt in ((HEAT, 8), (BURG, 16)):
        s0, u0, r0 = _run(mk, Nt); s1, u1, r1 = _run(mk, Nt, stop_bound='q')
        assert _digest(u0, r0) == _digest(u1, r1) and _counts(s0) == _counts(s1)
        assert all(r['stop_bound'] == 0.0 for r in r0)

# digests of the PRE-PATCH tree (788a000c, laptop numpy 2.5.1 / OpenBLAS): every record field incl. the R19 stop fields + the
# final state; machine-dependent BLAS may differ elsewhere, so gated like test_record_identity (HOI_RECORD_DIGEST=1)
PRE_PATCH = {'heat32_8': (HEAT, 8, 5, '1543760465a1b71f8a4d0ac2fe2f0c00ea6a422b3f4cfe18e2450c2364975368'),
             'burg64_16': (BURG, 16, 13, '2369b786bbccc188891e0af690e9ecb5eadea2ec00963ff2380b1ac6ccd0c4d1')}
@pytest.mark.skipif(os.environ.get('HOI_RECORD_DIGEST') != '1', reason='laptop-only bit check (set HOI_RECORD_DIGEST=1)')
@pytest.mark.parametrize('name', sorted(PRE_PATCH))
def test_default_bit_identical_to_pre_patch(name):
    mk, Nt, n, dig = PRE_PATCH[name]; s, u, rec = _run(mk, Nt)
    assert (len(rec), _digest(u, rec)) == (n, dig)

def test_generated_record_default_bit_identical(tmp_path, monkeypatch):
    """a generated records.npz (datasets.generate_setting, default): every pre-existing field byte-identical to the same run
    written with the pre-patch field set; the new fields appended; meta stop_bound = 'q'"""
    from HighOrderIntegration.io.records import write_records
    monkeypatch.setattr(paths, 'DATA', str(tmp_path / 'data')); monkeypatch.delenv('HOI_STOP_BOUND', raising=False)
    kw = dict(M=32, S=45.0, tau=0.045, width=0.42, kappa0=0.95, n_exp=3.0)
    d = datasets.generate_setting('F1', kw, (8,), 'val', verbose=False)[0]
    eq = splits.make_equation('F1', kw); rec = []; s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec); s.advance(eq.u0(), eq.T / 8, eq.T, start='ramp')
    old = [{k: r[k] for k in datasets.RECORD_KEYS_673D + datasets.STOP_RECORD_KEYS} for r in rec]; write_records(str(tmp_path / 'old'), old, {})
    zn, zo = np.load(os.path.join(d, 'records.npz')), np.load(tmp_path / 'old' / 'records.npz')
    assert set(zn.files) == set(zo.files) | set(datasets.STOP_BOUND_RECORD_KEYS)
    for k in zo.files: assert zn[k].dtype == zo[k].dtype and zn[k].tobytes() == zo[k].tobytes(), k
    assert np.all(zn['stop_bound'] == 0.0)
    m = json.load(open(os.path.join(d, 'meta.json'))); assert m['stop_bound'] == 'q' and m['finished'] and m['nrecords'] == len(rec)

# ---------------------------------------------------------------- 2. 'exact' vs 'q'
def _snapshot(mk, Nt, k):
    """a deep copy of the integrator just before constant step k (and its t, h)"""
    eq = mk(); rec = []; s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec); orig = s.step; cnt = [0]; out = {}
    def w(t, h):
        if cnt[0] == k: c = copy.deepcopy(s); c.__dict__.pop('step', None); out['s'] = (c, t, h)
        cnt[0] += 1; return orig(t, h)
    s.step = w; s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp'); return out['s']

def _one(snap, sb, crate=None, **o):
    c, t, h = snap; c = copy.deepcopy(c); c.opts['stop_bound'] = sb; c.opts.update(o)
    if crate is not None: c.crate_p = crate
    rec = c.opts['record']; n0 = len(rec); u = c.step(t, h)
    return u, (rec[-1] if len(rec) > n0 else None), c

def test_exact_stops_later_at_q07():
    """q ~ 0.7 on the first pass, predictor at distance d of the fixed point such that theta e / ||du_1|| = 1.5: 'q' accepts
    after one pass (0.7 <= 1.5), 'exact' does not (0.7/0.3 = 2.33 > 1.5) and its accepted state is nearer the fixed point"""
    snap = _snapshot(HEAT, 16, 5)
    us, rt, _ = _one(snap, 'q', crate=1.0, E1=1e-12)                         # the fixed point (floor-converged)
    assert rt['npass'] > 3
    x = np.linspace(0, 2 * np.pi, us.size, endpoint=False); d = 1e-6 * np.sin(x)
    _, r, _ = _one(snap, 'q', crate=0.7, pred_given=us + d); d = d * (r['theta'] * r['e_prev_used']) / (1.5 * r['nd1'])
    uq, rq, _ = _one(snap, 'q', crate=0.7, pred_given=us + d); ue, re_, _ = _one(snap, 'exact', crate=0.7, pred_given=us + d)
    assert 1.3 < rq['theta'] * rq['e_prev_used'] / rq['nd1'] < 1.7
    assert rq['npass'] == 1 and re_['npass'] >= 2 and rq['rate0'] == re_['rate0'] == 0.7
    assert rq['stop_fac'] == 0.7 and re_['stop_bound'] == 1.0 and rq['stop_bound'] == 0.0
    assert np.linalg.norm(ue - us) < 0.1 * np.linalg.norm(uq - us)

def test_exact_identical_when_q_small():
    """conduction (F1 heater, val setting at M = 64): the rates are ~1e-2, q/(1-q) ~ q, every stop decision is the same, so
    the run is bit-identical apart from the stop_bound / stop_fac record fields"""
    kw = dict(M=64, S=45.0, tau=0.045, width=0.42, kappa0=0.95, n_exp=0.7); mk = lambda: splits.make_equation('F1', kw)
    sq, uq, rq = _run(mk, 16); se, ue, re_ = _run(mk, 16, stop_bound='exact')
    assert len(rq) == len(re_) > 0 and _counts(sq) == _counts(se) and np.array_equal(uq, ue)
    for a, b in zip(rq, re_):
        assert a['npass'] == b['npass'] and np.array_equal(a['u1'], b['u1'])
        if a['npass'] > 1: assert a['rate_stop'] == b['rate_stop'] < 0.05      # the measured rate at the stop: identical and small

def test_first_pass_keeps_carried_rate():
    """the first pass uses the current carried rate min(1, crate_p) in both bounds; 'exact' only applies q/(1-q) to it"""
    snap = _snapshot(HEAT, 16, 5)
    for crate, r0 in ((0.2, 0.2), (0.5, 0.5), (1.7, 1.0)):
        _, rq, _ = _one(snap, 'q', crate=crate); _, re_, _ = _one(snap, 'exact', crate=crate)
        assert rq['rate0'] == re_['rate0'] == r0
        if re_['npass'] == 1: assert re_['stop_fac'] == pytest.approx(stop_factor(r0, 'exact'))

def test_cap_at_09():
    assert stop_factor(0.5, 'exact') == pytest.approx(1.0) and stop_factor(0.9, 'exact') == pytest.approx(9.0)
    assert stop_factor(0.95, 'exact') == stop_factor(5.0, 'exact') == pytest.approx(9.0) and STOP_QCAP == 0.9
    assert stop_factor(0.1, 'exact') == pytest.approx(0.1 / 0.9) and stop_factor(0.0, 'exact') == 0.0
    assert stop_factor(0.95, 'q') == 0.95 and stop_factor(1.0, 'q') == 1.0                            # 'q': the rate itself
    snap = _snapshot(HEAT, 16, 5); _, r, _ = _one(snap, 'exact', crate=0.97)
    assert r['rate0'] == 0.97 and (r['npass'] > 1 or r['stop_fac'] == pytest.approx(9.0))

def test_nan_inf_guards():
    for bad in (math.nan, math.inf, -math.inf, -0.5): assert stop_factor(bad, 'exact') == pytest.approx(9.0)
    snap = _snapshot(HEAT, 16, 5)
    for crate in (math.nan, math.inf):
        u, r, _ = _one(snap, 'exact', crate=crate); assert r is not None and np.all(np.isfinite(u)) and r['npass'] >= 1

def test_bad_option():
    with pytest.raises(ValueError): REGISTRY['rHEM3'](HEAT(), stop_bound='qq')
    with pytest.raises(ValueError): datasets.resolve_stop_bound('loose')

# ---------------------------------------------------------------- 3. generator: flag, root, record fields, meta
def test_generator_exact_root_and_fields(tmp_path, monkeypatch):
    kw = dict(M=32, case='steep', mean=1.15, amp=0.85, steep=2.8, kappa0=0.25, n_exp=1.0)
    monkeypatch.setattr(paths, 'DATA', str(tmp_path / 'data'))
    monkeypatch.setenv('HOI_STOP_BOUND', 'exact')
    with pytest.raises(ValueError, match='data_qexact'): datasets.generate_setting('F3', kw, (16,), 'val', verbose=False)     # never into the production root
    assert not os.path.exists(tmp_path / 'data' / 'val')
    monkeypatch.setattr(paths, 'DATA', str(tmp_path / 'data_qexact'))
    d = datasets.generate_setting('F3', kw, (16,), 'val', verbose=False)[0]
    m = json.load(open(os.path.join(d, 'meta.json'))); z = np.load(os.path.join(d, 'records.npz'))
    assert m['stop_bound'] == 'exact' and m['finished'] and m['nrecords'] == z['u1'].shape[0] > 0
    for k in datasets.STOP_RECORD_KEYS + datasets.STOP_BOUND_RECORD_KEYS: assert k in z.files, k
    assert np.all(z['stop_bound'] == 1.0) and np.all(z['npass'] >= 1) and np.all(z['theta'] == 0.1)
    ok = np.isfinite(z['stop_fac'])
    assert np.allclose(z['stop_fac'][ok], np.minimum(z['rate_stop'][ok], 0.9) / (1 - np.minimum(z['rate_stop'][ok], 0.9)))
    with pytest.raises(ValueError, match='legacy'): datasets.generate_setting('F3', kw, (16,), 'legacy_x', verbose=False)   # never into HOI_DATA_LEGACY
    monkeypatch.setenv('HOI_STOP_BOUND', 'q')            # the data_qexact root takes 'exact' records only
    with pytest.raises(ValueError, match='exact'): datasets.generate_setting('F3', kw, (24,), 'val', verbose=False)
    monkeypatch.delenv('HOI_STOP_BOUND')
    assert datasets.resolve_stop_bound() == 'q' and datasets.resolve_stop_bound('exact') == 'exact'

# ---------------------------------------------------------------- 4. packed tasks + requeue safety
def test_pack_plan_partition():
    for split, n in (('val', 7), ('train', 240)):
        P = datasets.pack_plan(split, n); allix = sorted(i for v in P.values() for i in v)
        S = splits.settings(split); assert allix == [i for i, (f, kw, l) in enumerate(S) if not (l and l[0] == 'tol')]
        assert len(P) == n and all(P[k] for k in P) and P == datasets.pack_plan(split, n)          # every task has work; deterministic
    W = [sum(datasets._pack_weight(splits.settings('train')[i][1], splits.settings('train')[i][2]) for i in v) for v in datasets.pack_plan('train', 240).values()]
    assert max(W) < 1.6 * (sum(W) / len(W))                                                          # balanced (longest-first)
