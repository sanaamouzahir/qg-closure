"""The six global rHEM3 rules of 23 Oct (rules_v='g6_20261023'; integrators/sanaa/rhem3.py module top), the R2 / R3c
stop-rule options, and the run-metric set (benchmark/run_metrics.py). Laptop toy cells only (synthetic v3 nets of
tests/test_nn2only_trace.py; F3 / F4 / F6 at M = 24), real modules (L011).
  rule 1  threshold / cap values: picard_rate 0.98 (rHEM3-base and the class default), cap 0.98 in q/(1-q); legacy 0.9 / 0.9
  rule 2  no in-pass recompute: L builds per main step == 1 + passes EXACTLY (spy on _L, steps without retry / fallback), no
          main-step nLrefresh, slow passes counted; the 4th slow pass of an attempt rejects (trace rows: <= 3 slow passes per
          attempt, every slow-cap rejection after exactly 3); the passes equal the legacy run's (the refresh was a no-op)
  rule 3  Phi first: on a pass where the plain-Phi test fires, the net is never called (spy on _nn_infer == trace rows)
  rule 4  floor first: a floor pass calls no net; a pass on which the net ran is never accepted by the floor
  rule 5  the retry never builds L at u_n (spy on _L arguments inside the retry), its start is u_Q or u_H by the formula
          (recomputed independently from the history with ml.features.hermite_u and the quintic weights), hand cases for both
          branches of retry_start_choice; u_H exact for a cubic in t (any spacing)
  rule 6  a pass rate > 1 rejects at once (trace: every rate test above 1 ends the attempt; no slow-pass allowance)
  R2 / R3c  hand-computed bounds (rule_R2.md / rule_R3.md patch specs), the documented limits, and an in-loop run each
  metrics  every REQUIRED_ROW_KEYS key present and finite-or-explicit-NaN on a real evaluate.timed_run row (+ sidecar)
The g6 tests build with rules_v='g6_20261023' EXPLICITLY (_b; the default is g7_20261024 since 24 Oct). The g7 rules (7a the
60-pass cap rejects, 7b the floor on |D_k| after the net), the 24 Oct metric / trace fixes and the bit identity of g6 to ea95704a
are tested in tests/test_rhem3_rules_g7.py."""
import json, math, os, sys
import numpy as np, pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_nn2only_trace import models          # noqa: F401  (the synthetic-nets module fixture)
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.sanaa import rhem3 as R3
from HighOrderIntegration.integrators.sanaa.coefficients import QUINTIC
from HighOrderIntegration.integrators.base import hermite_cubic, hermite_cubic_weights
from HighOrderIntegration.benchmark import protocols as PR, run_metrics as RM, group as BG
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.validation import fullT as FT
from HighOrderIntegration.ml.features import hermite_u

CELLS = {'F3': (24, 32), 'F4': (24, 64), 'F6': (24, 16)}
LEG = R3.RULES_LEGACY
G6 = R3.RULES_G6
N2 = ('rHEM3-base', dict(pass_net='n2_v3'))
N2loop = ('rHEM3-base', dict(pass_net='n2_v3_loop1'))
CR = ('rHEM3-base', dict(pass_net='n2_v3', pass_stop='corrected_rate'))
BASE = ('rHEM3-base', {})

def _eq(fam):
    M, _ = CELLS[fam]
    for g in ('T1hiM', 'T5hiM'):
        for f, kw, _n in splits.settings(g):
            if f == fam: return splits.make_equation(f, dict({k: v for k, v in kw.items() if k != 'M'}, M=M))
    return splits.make_equation(fam, dict(M=M))

def _b(arm, fam='F3', **kw):
    sc, o = arm; kw.setdefault('rules_v', G6); return REGISTRY[sc](_eq(fam), backend=PR.BACKEND, **dict(o, **kw))     # g6 unless told

def _adv(s, fam='F3', Nt=None):
    eq = s.p; return s.advance(eq.u0(), eq.T / (Nt or CELLS[fam][1]), eq.T, start=PR.START)

def _traced(s, fam='F3', Nt=None):
    rec, on, off = FT.attach_v3_trace(s); on()
    try: u = _adv(s, fam, Nt)
    finally: off()
    return u, rec

# ------------------------------------------------------------------------------------------------------------ rule 1
def test_rule1_threshold_and_cap(models):
    for arm in (BASE, N2, CR):
        s = _b(arm); assert s.rules_v == R3.RULES_G6 and R3.RULES_DEFAULT == R3.RULES_G7
        assert s.opts['picard_rate'] == 0.98 and s._picard_rate == 0.98 and s._qcap == 0.98 == R3.STOP_QCAP
        l = _b(arm, rules_v=LEG); assert l.opts['picard_rate'] == 0.9 and l._picard_rate == 0.9 and l._qcap == 0.9
    p = REGISTRY['rHEM3'](_eq('F3'), backend=PR.BACKEND); assert p._picard_rate == 0.98 and 'picard_rate' not in p.opts
    assert REGISTRY['rHEM3'](_eq('F3'), backend=PR.BACKEND, rules_v=LEG)._picard_rate == 0.5        # the legacy class default
    for k in ('rHEM3-NP', 'rHEM3-N', 'rHEM3-est', 'rHEM3-NPN'):                                      # no rHEM3 Stage A entry keeps 0.9 silently
        f = REGISTRY[k]; assert f.__code__.co_names.count('_pr3') == 1, k
    assert R3.stop_factor(0.99, 'exact') == pytest.approx(49.0) and R3.stop_factor(math.nan, 'exact') == pytest.approx(49.0)
    assert R3.stop_factor(0.5, 'exact') == pytest.approx(1.0) and R3.stop_factor(0.95, 'exact', R3.STOP_QCAP_LEGACY) == pytest.approx(9.0)
    with pytest.raises(ValueError): _b(BASE, rules_v='g7')
    with pytest.raises(ValueError, match='rule 4'): _b(N2, pass_floor='legacy')        # an explicit contradiction is refused

# ------------------------------------------------------------------------------------------------------------ rule 2
def _L_spy(s):
    """per main step: (L builds, passes, retried, fell back)"""
    rows = []; cur = {}; f0 = s._L; st0 = s.step
    def L(u): cur['L'] = cur.get('L', 0) + 1; return f0(u)
    def step(t, h):
        main = hasattr(s.c, 'start_counts'); cur.clear(); k0 = s.c.nnewton; fb0 = s.c.nsubfb; r0 = s._rs.n_retry_uQ + s._rs.n_retry_uH; lr0 = s.c.nLrefresh
        u = st0(t, h)
        if main: rows.append(dict(L=cur.get('L', 0), passes=s.c.nnewton - k0, fb=s.c.nsubfb - fb0, retry=s._rs.n_retry_uQ + s._rs.n_retry_uH - r0, refresh=s.c.nLrefresh - lr0))
        return u
    s._L = L; s.step = step
    return rows

@pytest.mark.parametrize('arm,fam,pr', [(BASE, 'F3', 0.05), (N2, 'F3', 0.05), (CR, 'F4', 0.3), (N2loop, 'F6', 0.05)],
                         ids=['base-F3', 'N2-F3', 'CR-F4', 'N2loop-F6'])
def test_rule2_no_recompute_L_builds_per_step(models, arm, fam, pr):
    s = _b(arm, fam, picard_rate=pr); rows = _L_spy(s); _adv(s, fam)
    clean = [r for r in rows if r['fb'] == 0 and r['retry'] == 0]
    assert clean and all(r['L'] == 1 + r['passes'] for r in clean), [r for r in clean if r['L'] != 1 + r['passes']][:3]
    assert all(r['refresh'] == 0 for r in clean)
    assert s._rs.n_slow_pass > 0, 'no slow pass on this cell: rule 2 not exercised'
    # the removed refresh was a no-op: the legacy run (refresh recomputed) takes exactly the same main-step passes when no step
    # was retried (the retry is the one deliberate difference, rule 5)
    if not any(r['retry'] for r in rows):
        l = _b(arm, fam, picard_rate=pr, rules_v=LEG); lrows = _L_spy(l); _adv(l, fam)
        assert [r['passes'] for r in rows] == [r['passes'] for r in lrows]

def _attempts(rec):
    A = {}
    for r in rec['rates']: A.setdefault((r['step'], r['attempt']), []).append(r)
    return A

@pytest.mark.parametrize('arm,fam,pr', [(BASE, 'F4', 0.05), (CR, 'F4', 0.05), (N2, 'F3', 0.05)], ids=['base', 'CR', 'N2'])
def test_rule2_fourth_slow_pass_rejects(models, arm, fam, pr):
    s = _b(arm, fam, picard_rate=pr); u, rec = _traced(s, fam); A = _attempts(rec)
    n_cap = 0
    for key, rr in A.items():
        slow = [r for r in rr if r['outcome'] == 'slow_pass']; assert len(slow) <= 3, key
        rais = [r for r in rr if r['outcome'] == 'raise' and 'do not contract' in r['exception']]
        if rais: n_cap += 1; assert len(slow) == 3 and rr[-1] is rais[-1] and 1.0 >= rais[-1]['rho'] > pr, (key, rr)
    assert n_cap > 0 and n_cap == s._rs.n_reject_slow_cap, (n_cap, s._rs.n_reject_slow_cap)

# ------------------------------------------------------------------------------------------------------------ rule 6
def test_rule6_rate_above_one_rejects_at_once(models):
    """a pass rate > 1 never gets a slow-pass allowance: the attempt ends at that rate test (trace: the last rate row of the
    attempt, outcome 'raise'). The exception is rule 6's, or -- on a first step, whose attempt runs with the predictor-fallback
    switch on -- the existing _PredFallback (rho > max(picard_rate, 2 crate_p)), which also ends the attempt at once. Toys with
    rate > 1: F3 at Nt = 8 and F4 at Nt = 12 (coarse steps), base and corrected-rate arms."""
    seen = n6 = 0
    for arm in (BASE, CR):
        for fam, Nt in (('F3', 8), ('F4', 12)):
            s = _b(arm, fam); u, rec = _traced(s, fam, Nt=Nt)
            for key, rr in _attempts(rec).items():
                for i, r in enumerate(rr):
                    if r['rho'] > 1.0:
                        seen += 1; assert r['outcome'] == 'raise' and i == len(rr) - 1, (arm, key, rr)
                        assert 'rule 6' in r['exception'] or '_PredFallback' in r['exception'], r['exception']
                        n6 += 'rule 6' in r['exception']
            assert s._rs.n_slow_pass == 0 or all(r['rho'] <= 1.0 for rr in _attempts(rec).values() for r in rr if r['outcome'] == 'slow_pass')
    assert seen > 0 and n6 > 0, (seen, n6)

# ------------------------------------------------------------------------------------------------------------ rules 3 / 4
def _net_spy(s):
    calls = [0]; f0 = s._nn_infer
    def nn(net, x):
        if net is s._ml_pass[0]: calls[0] += 1
        return f0(net, x)
    s._nn_infer = nn; return calls

@pytest.mark.parametrize('arm', [N2, N2loop, CR, ('rHEM3-base', dict(pass_net='n2_v3', pass_stop='drate_dc')),
                                 ('rHEM3-base', dict(pass_net='n2_v3_loop1', pass_stop='trust_charge'))], ids=['N2', 'N2loop', 'CR', 'R3c', 'R2'])
def test_rule3_phi_first_never_calls_the_net(models, arm):
    s = _b(arm); calls = _net_spy(s); u, rec = _traced(s)
    P = [p for p in rec['passes'] if p['mode'] == 'picard']
    pre = [p for p in P if p['trace_skip'] == 'phi_first']
    assert pre and all(p['stop_by'] == 'base_prestop' and p['c_norm'] == 0.0 and math.isnan(p['q_in']) for p in pre)
    assert calls[0] == sum(1 for p in P if p['trace_skip'] == '') == s._rs.n_net_calls_pass
    # every Phi-first stop is the base test with the g6 cap
    assert all(R3.stop_factor(p['q_stop'], 'exact') * p['d_norm'] <= p['threshold'] for p in pre)

@pytest.mark.parametrize('arm', [N2, CR], ids=['N2', 'CR'])
def test_rule4_floor_first(models, arm):
    """newton_tol 1e-4 makes the floor fire on the toy: a floor pass runs no net and is accepted by the floor; a net pass is never
    accepted by the floor (only by the rule's bound)"""
    s = _b(arm, newton_tol=1e-4); calls = _net_spy(s); u, rec = _traced(s)
    P = [p for p in rec['passes'] if p['mode'] == 'picard']; fl = [p for p in P if p['trace_skip'] == 'floor_first']
    assert fl and all(p['c_norm'] == 0.0 and p['stop_by'] == 'floor' for p in fl)
    assert not any(p['stop_by'] == 'floor' and p['c_norm'] > 0 for p in P)
    assert calls[0] == sum(1 for p in P if p['trace_skip'] == '')
    with pytest.raises(ValueError): _b(N2, pass_floor='legacy')

# ------------------------------------------------------------------------------------------------------------ rule 5
def test_rule5_uH_exact_for_cubics():
    rng = np.random.default_rng(3)
    for _ in range(20):
        c = rng.normal(size=4); t0, t1 = sorted(rng.uniform(-2, 2, size=2)); t1 += 0.1; tau = rng.uniform(-3, 4)
        p = lambda t: c[0] + c[1] * t + c[2] * t ** 2 + c[3] * t ** 3; dp = lambda t: c[1] + 2 * c[2] * t + 3 * c[3] * t ** 2
        assert hermite_cubic((t0, t1), (p(t0), p(t1)), (dp(t0), dp(t1)), tau) == pytest.approx(p(tau), rel=1e-12, abs=1e-12)
    # not exact for a quartic (the test can fail)
    q = lambda t: t ** 4; dq = lambda t: 4 * t ** 3
    assert abs(hermite_cubic((0.0, 1.0), (q(0), q(1)), (dq(0), dq(1)), 2.0) - q(2.0)) > 1.0
    un, um, fn, fm = rng.normal(size=(4, 7)); h = 0.3
    assert np.allclose(hermite_cubic((-h, 0.0), (um, un), (fm, fn), h), hermite_u(un, um, fn, fm, h), rtol=1e-13, atol=1e-13)
    assert hermite_cubic_weights(-1.0, 0.0, 1.0) == pytest.approx((5.0, 2.0, -4.0, 4.0))

def test_rule5_start_choice_hand_cases():
    un = np.array([3.0, 4.0]); h = 0.5                    # |u_n| = 5, thr = 0.125 * 5 / 120 = 0.005208333...
    thr = 0.125 * 5.0 / 120.0
    w, sQ, t = R3.retry_start_choice(np.array([1.0, 1.0]), np.array([1.0, 1.0 + 0.004]), un, h)
    assert w == 'uQ' and sQ == pytest.approx(0.004) and t == pytest.approx(thr)
    w, sQ, t = R3.retry_start_choice(np.array([1.0, 1.0]), np.array([1.0 + 0.003, 1.0 + 0.005]), un, h)      # |.| = 0.005831 > thr
    assert w == 'uH' and sQ == pytest.approx(math.hypot(0.003, 0.005))
    w, _, _ = R3.retry_start_choice(np.zeros(2), np.array([thr, 0.0]), un, h); assert w == 'uQ'           # equality: u_Q

@pytest.mark.parametrize('fam,pr', [('F3', 0.05), ('F4', 0.3)])
def test_rule5_retry_never_builds_L_at_un_and_picks_the_formula(models, fam, pr):
    s = _b(BASE, fam, picard_rate=pr); f0 = s._L; seen = []
    def L(u):
        if getattr(s, '_in_retry', False):
            (tn, un), (tm, um), (tq, uq) = s.hist[-1], s.hist[-2], s.hist[-3]; h = tn - tm
            fn, fm, fq = (s._fc[float(t)][0] for t in (tn, tm, tq))
            assert not np.array_equal(u, un), 'the retry built L at u_n'
            if not seen or seen[-1][0] != s._rs.n_retry_uQ + s._rs.n_retry_uH:      # the first L of this retry = L(start)
                uQ = QUINTIC[0] * uq + QUINTIC[1] * h * fq + QUINTIC[2] * um + QUINTIC[3] * h * fm + QUINTIC[4] * un + QUINTIC[5] * h * fn
                uH = hermite_u(un, um, fn, fm, h)                                       # independent of base.hermite_cubic
                want = 'uQ' if np.linalg.norm(uQ - uH) <= h ** 3 / 120.0 * np.linalg.norm(un) else 'uH'
                assert np.allclose(u, uQ if want == 'uQ' else uH, rtol=1e-12, atol=1e-14) and s._retry_start == want
                seen.append((s._rs.n_retry_uQ + s._rs.n_retry_uH, want))
        return f0(u)
    s._L = L; _adv(s, fam)
    assert seen and len(seen) == s._rs.n_retry_uQ + s._rs.n_retry_uH and s._rs.n_retry_un == 0
    assert [w for _, w in seen] == [r['start'] for r in s._rs.retry_log]
    l = _b(BASE, fam, picard_rate=pr, rules_v=LEG); _adv(l, fam)
    assert l._rs.n_retry_un > 0 and l._rs.n_retry_uQ + l._rs.n_retry_uH == 0           # legacy: the u_n restart, kept

# ------------------------------------------------------------------------------------------------------------ R2 / R3c
def _x(**kw):
    d = dict(k=3, v3r=True, d=None, D=None, c=None, c_prev=None, nd_d=1.0, nd_D=0.5, nc=0.6, nd_prev=2.0, q_phi=0.4, q_hist=[], crate_p=1.0,
             theta=0.1, e_prev=1.0, sbound='exact', tight=False, state={}, opts={}, qcap=R3.STOP_QCAP_LEGACY, nd_D_prev=1.0, nc_prev=0.0)
    d.update(kw); return R3.StopIn(**d)

def test_R2_hand_case_and_limits():
    e = R3._rule_trust(_x())                      # eps^ = (1/2)/0.4 = 1.25 -> alpha 1; q~ = max(0.5, 0.4) = 0.5 (k=3 > 2: q_D = 0.5)
    assert e.bound == pytest.approx(1.1) and e.info['trust_bound'] == pytest.approx(1.1) and e.info['trust_alpha'] == 1.0
    assert R3._rule_nn2(_x()).bound == pytest.approx(0.4 / 0.6 + 0.6)
    for kw in (dict(nc=0.0), dict(k=0), dict(v3r=False)):
        assert R3._rule_trust(_x(**kw)) == R3._rule_nn2(_x(**kw)), kw
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = _x(k=int(rng.integers(0, 6)), nd_d=rng.uniform(1e-3, 1), nd_D=rng.uniform(1e-3, 1), nc=rng.uniform(0, 1), nd_prev=rng.uniform(1e-3, 2),
               q_phi=rng.uniform(0, 1), nd_D_prev=rng.uniform(0, 2), qcap=R3.STOP_QCAP)
        assert R3._rule_trust(x).bound <= R3._rule_nn2(x).bound
    assert R3.STOP_RULES['trust_charge'].gate_ok is False and R3.STOP_RULES['trust_charge'].post_rate is False

def test_R3c_hand_case():
    x = _x(nc=3e-3, nc_prev=1e-2, nd_D=1e-2, nd_prev=5e-2, k=2)      # q_D = 0.2 -> fac 0.25
    assert R3._rule_r3c(x).bound == pytest.approx(0.25 * 1e-2 + 0.5 * 7e-3)
    assert R3._rule_r3c(_x(v3r=False)) == R3._rule_drate(_x(v3r=False))
    assert R3.STOP_RULES['drate_dc'].post_rate is True and R3.STOP_RULES['drate_dc'].gate_ok is True

def test_R3c_beta0_is_corrected_rate(models, monkeypatch):
    monkeypatch.setattr(R3, 'R3C_BETA', 0.0)
    a = _b(('rHEM3-base', dict(pass_net='n2_v3', pass_stop='drate_dc'))); b = _b(CR)
    ua, ub = _adv(a), _adv(b); assert np.array_equal(ua, ub) and a.c.nnewton == b.c.nnewton and a.c.led.counts == b.c.led.counts

@pytest.mark.parametrize('ps', ['trust_charge', 'drate_dc'])
def test_R2_R3c_in_loop(models, ps):
    for fam in CELLS:
        s = _b(('rHEM3-base', dict(pass_net='n2_v3_loop1', pass_stop=ps)), fam); u = _adv(s, fam)
        assert u is not None and np.all(np.isfinite(u)) and s._rs.n_net_calls_pass > 0

# ------------------------------------------------------------------------------------------------------------ legacy option
def test_legacy_keeps_the_old_mechanics(models):
    """legacy: no Phi-first, refreshes recomputed, retry at u_n (bit identity vs a6e9ef8c: tests/test_rhem3_stop_options.py)"""
    s = _b(N2, rules_v=LEG); _adv(s); assert s._rs.n_stop_phi_first == 0 and not s._pre_on and not s._slow_noop
    g = _b(N2); _adv(g); assert g._rs.n_stop_phi_first > 0 and g._pre_on and g._slow_noop and g._floor_net

# ------------------------------------------------------------------------------------------------------------ metrics
def test_metric_defs_cover_every_key():
    assert set(RM.SCHEME_KEYS) <= set(RM.DEFS) and set(RM.REQUIRED_ROW_KEYS) - {'cost_convention'} <= set(RM.DEFS) | {'cost_convention'}
    assert all(isinstance(v, str) and v for v in RM.DEFS.values())

def _price(key):
    import zlib
    if key.startswith('axpy[n='): return 1e-6 + 4.5e-10 * int(key[len('axpy[n='):-1])
    if key == 'f': return 1e-4
    return 1e-6 * (1 + (zlib.crc32(key.encode()) % 997) / 97.0)

def _tables(root, keys, fam, M):
    import csv
    os.makedirs(os.path.join(root, 'csv'), exist_ok=True)
    for m in (M, 2 * M, 4 * M):
        ks = (set(keys) if m == M else set()) | {f'axpy[n={m}]', f'axpy[n={m + 1}]', 'f'}
        with open(os.path.join(root, 'csv', f'prices_{fam}_M{m}.csv'), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['key', 'median_s'])
            for k in sorted(ks): w.writerow([k, repr(_price(k))])

@pytest.mark.parametrize('arm,pr', [(N2loop, 0.05), (BASE, None), (CR, None)], ids=['N2loop-retry', 'base', 'CR'])
def test_every_metric_saved_on_a_real_row(models, monkeypatch, tmp_path, arm, pr):
    from HighOrderIntegration.benchmark import refcache as RC
    from HighOrderIntegration.equations.base import Equation
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    fam = 'F3'; eq = _eq(fam); ref = eq.reference()
    monkeypatch.setattr(E, 'REF_BUILD', False); monkeypatch.setenv('HOI_REF_NOBUILD', '1'); monkeypatch.setenv('HOI_LEDGER_DIR', str(tmp_path / 'ledger'))
    monkeypatch.setattr(RC, 'install', lambda e: (setattr(e, '_cache', {RC.KEY(e): ref}), dict(path='fake', kind='radau'))[1])
    monkeypatch.setattr(E, 'WALL_REPEATS', 1); monkeypatch.setattr(E, 'WALL_WARMUP', 0)
    o = dict(arm[1], **({} if pr is None else dict(picard_rate=pr)))
    s0 = REGISTRY[arm[0]](_eq(fam), backend=PR.BACKEND, **o); _adv(s0, fam)
    pd = str(tmp_path / 'prices'); _tables(pd, s0.c.led.totals_by_key(), fam, CELLS[fam][0]); monkeypatch.setenv('HOI_PRICE_DIR', pd)
    row = E.timed_run(_eq(fam), arm[0], o, 'ladder', CELLS[fam][1], arm='x')
    bad = RM.check_row(row); assert not bad, bad
    assert row['scheme_rules'] == R3.RULES_DEFAULT and row['cost_convention'] == BG.COST_CONVENTION and np.isfinite(row['err'])
    assert json.loads(row['scheme_code_sha256'])['integrators/sanaa/rhem3.py'] == RM.file_sha_lf(R3.__file__)
    assert row['m_passes_total_start_incl'] == row['nnewton'] and row['m_refreshes'] == row['nLrefresh']
    assert row['m_passes_main'] + row['m_passes_subfb'] == row['m_passes_total_start_excl']        # identity (L003)
    assert sum(row[f'm_passes_hist_{b}'] for b in RM.PASS_HIST_BINS) == row['nsteps']
    assert row['m_stop_bound'] + row['m_stop_floor'] + row['m_stop_phi_first'] + row['m_stop_accept_phi'] + row['m_stop_other'] + row['m_attempts_rejected'] == row['m_attempts']
    assert row['m_reject_rate_gt1'] + row['m_reject_slow_cap'] + row['m_reject_pass_cap'] + row['m_reject_other'] + row['m_first_step_reject'] >= row['m_attempts_rejected']
    assert row['m_refreshes_main'] <= row['m_refreshes'] and np.isfinite(row['m_q_D_median']) and np.isfinite(row['m_q_phi_median'])
    doc = json.load(open(row['ledger_json']))
    assert doc['counts_bk_by_kind'] is not None and set(doc['counts_bk_by_kind']) == {'est', 'secant', 'guess', 'tests'}
    assert set(doc['run_metrics_defs']) == set(RM.DEFS) and doc['run_metrics']['scheme_rules'] == R3.RULES_DEFAULT
    if pr is not None:
        assert row['m_retry_uQ'] + row['m_retry_uH'] > 0 and row['C_retry_work'] > 0 and row['m_nsubfb'] > 0 and row['C_fallback_work'] > 0
        assert row['C_retry_work'] + row['C_fallback_work'] <= row['Cmeas']

# ------------------------------------------------------------------------------------------------------------ the next job's arms
# Sanaa's final arm list (23 Oct; 8 arms, gate only at q = 0.2), all under the rules_v DEFAULT (g7_20261024 since 24 Oct). Phi-first is global, so the old drop_corr arms
# are subsumed. Each arm string is parsed by evaluate.parse_arms (the job's own parser), constructs, and runs on a toy cell.
NEXT_JOB_ARMS = ('base=rHEM3-base;'
                 'N2=rHEM3-base:pass_net=n2_v3;'
                 'N2loop=rHEM3-base:pass_net=n2_v3_loop1;'
                 'N2_Drate=rHEM3-base:pass_net=n2_v3,pass_stop=corrected_rate;'
                 'N2loop_Drate=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate;'
                 'N2loop_R2=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=trust_charge;'
                 'N2loop_R3c=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drate_dc;'
                 'N2loop_Drate_gate20=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_gate=0.2')

def _next_arms():
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E
    return E.parse_arms(NEXT_JOB_ARMS)

@pytest.mark.parametrize('key', [e.split('=')[0] for e in NEXT_JOB_ARMS.split(';')])
def test_next_job_arm_constructs_and_runs(models, key):
    sc, o = _next_arms()[key]
    s = REGISTRY[sc](_eq('F3'), backend=PR.BACKEND, **dict(o))
    assert s.rules_v == R3.RULES_G7 == R3.RULES_DEFAULT and s._qcap == 0.98 and s._picard_rate == 0.98 and s._g7 and s._g6
    assert s._stop_rule is R3.STOP_RULES[o.get('pass_stop')]
    if 'pass_gate' in o: assert s._gate == float(o['pass_gate'])
    u = _adv(s, 'F3'); assert u is not None and np.all(np.isfinite(u)) and s.c.nsteps > 0
    f = RM.fields(s); assert f['scheme_rules'] == R3.RULES_G7 and f['m_passes_main'] > 0 and f['m_net_skip_floor_first'] == 0
    if o.get('pass_net'):
        assert s._pre_on and not s._floor_net and s._rs.n_net_calls_pass > 0      # g7: Phi-first kept, no floor-first (7b)
        if 'pass_gate' in o: assert s._rs.n_skip_gate + s._rs.n_net_calls_pass > 0
