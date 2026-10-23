"""pass_gate=<q_gate> (22 Oct), used with pass_stop='drop_corr': the pass net runs (c_k computed) only when the latest Phi-secant
rate q_Phi > q_gate; otherwise c_k = 0 and the pass is plain Picard. Pass 0 uses the rate the code already uses. Stop = drop-c.
A gated-off pass is charged nothing for the net; a gated-on pass is. trace_gate_on is logged per pass.
Tiny toy cell (F3, M = 24, Nt = 32) and synthetic v3 nets: the fixture and helpers of tests/test_nn2only_trace.py.
  (a) gate = +inf == base, bit for bit (rHEM3-base vs N2+drop+inf; rHEM3-est (exact pass, NN3 est) vs NEdrop+inf)
  (b) gate = -inf == the NEdrop arm (and its N2 twin), bit for bit
  (c) ledger: net calls (nNN, the nn[<net>] ledger key, nMAC, nfeat) == the number of gated-on passes (intermediate gate)
  (d) the old arms are unchanged when the option is absent (pass_gate=None == absent; and == the committed HEAD rhem3.py)
  (e) trace on == trace off, with the gate (and the gate log is consistent: on <=> q > q_gate, c = 0 when off)"""
import os, sys, math, subprocess, importlib.util
import numpy as np, pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_nn2only_trace import models, ARMS, _build, _run, _same     # noqa: F401  (models: the module fixture)
from HighOrderIntegration.benchmark import ledger as LG
from HighOrderIntegration.integrators import registry as REG
from HighOrderIntegration.integrators.sanaa import rhem3 as R3

INF = float('inf')
N2 = ('rHEM3-base', dict(pass_net='n2_v3'))
N2DROP = ('rHEM3-base', dict(pass_net='n2_v3', pass_stop='drop_corr'))

def _with(arm, **kw):
    sc, o = arm; return sc, dict(o, **kw)

def _passes(rec):
    return [p for p in rec['passes'] if p['mode'] == 'picard']

def _mid_gate():
    """a q_gate inside the range of the measured secant rates of the toy run (so both gated-on and gated-off passes occur)"""
    rec = _run(_build(*_with(N2DROP, pass_gate=-INF)), trace=True)[3]
    q = sorted(p['trace_gate_q'] for p in _passes(rec) if np.isfinite(p['trace_gate_q']))
    assert len(q) >= 4 and q[0] < q[-1], q
    return 0.5 * (q[len(q) // 4] + q[(3 * len(q)) // 4])

# ------------------------------------------------------------------------------------------------ (a) gate = +inf == base
def test_a_gate_plus_inf_is_base(models):
    r0 = _run(_build('rHEM3-base', {}))
    r1 = _run(_build(*_with(N2DROP, pass_gate=INF)))
    assert _same(r0, r1), 'rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=inf != rHEM3-base'
    assert r1[1]['nNN'] == 0 and r1[1]['nMAC'] == 0 and r1[1]['nfeat'] == 0

def test_a_gate_plus_inf_is_est(models):
    """with the NN3 estimate: NEdrop + gate +inf == the est arm (rHEM3-est, no pass net, same estimator)"""
    r0 = _run(_build(*ARMS['est']))
    r1 = _run(_build(*_with(ARMS['NEdrop'], pass_gate=INF)))
    assert _same(r0, r1), 'NEdrop,pass_gate=inf != est'

def test_a_gate_plus_inf_exact_est(models):
    """exact estimate: rHEM3-est:est=exact + pass net + drop + gate +inf == rHEM3-est:est=exact"""
    r0 = _run(_build('rHEM3-est', dict(est='exact', E1=0.1)))
    r1 = _run(_build('rHEM3-est', dict(est='exact', E1=0.1, pass_net='n2_v3', pass_stop='drop_corr', pass_gate=INF)))
    assert _same(r0, r1), 'rHEM3-est:est=exact + gated-off net != rHEM3-est:est=exact'

# ------------------------------------------------------------------------------------------------ (b) gate = -inf == NEdrop
@pytest.mark.parametrize('arm', ['NEdrop', 'N2drop'])
def test_b_gate_minus_inf_is_drop(models, arm):
    a = ARMS['NEdrop'] if arm == 'NEdrop' else N2DROP
    r0 = _run(_build(*a)); r1 = _run(_build(*_with(a, pass_gate=-INF)))
    assert _same(r0, r1), f'{arm},pass_gate=-inf != {arm}'
    assert r1[1]['nNN'] > 0

# ------------------------------------------------------------------------------------------------ (c) the ledger
def _pre(p):
    return p.get('trace_prestop') is True or p['stop_by'] == 'base_prestop'

def test_c_net_calls_equal_gated_on_passes(models):
    """test-before-net (drop_corr): a gated-on pass whose BASE test already holds stops before the net (no call, no features,
    no MACs). Net calls == gated-on passes - passes stopped before the net"""
    g = _mid_gate(); s = _build(*_with(N2DROP, pass_gate=g))
    u, cnt, led, rec = _run(s, trace=True)
    P = _passes(rec); on = sum(1 for p in P if p['trace_gate_on'] is True); off = sum(1 for p in P if p['trace_gate_on'] is False)
    pre = [p for p in P if _pre(p)]
    assert on + off == len(P), 'trace_gate_on missing on some pass'
    assert on > 0 and off > 0, f'gate {g}: on {on} off {off} (the toy needs both)'
    assert pre and all(p['trace_gate_on'] is True and p['stopped'] and p['c_norm'] == 0.0 and p['base_ok'] for p in pre), 'prestop rows'
    assert all(p['stop_by'] == 'base_prestop' and p.get('trace_prestop') is True for p in pre)
    ncall = on - len(pre); net, meta = s._ml_pass
    assert cnt['nNN'] == ncall, f"nNN {cnt['nNN']} != gated-on {on} - prestop {len(pre)}"
    key = LG.net_key(net); nled = sum(v for k, v in led.items() if (k[-1] if isinstance(k, tuple) else k) == key)   # keys: (component, key)
    assert nled == ncall, f'ledger {key} {nled} != gated-on {on} - prestop {len(pre)}'
    assert cnt['nfeat'] == ncall, f"nfeat {cnt['nfeat']} != {ncall}"
    assert cnt['nMAC'] == ncall * meta['macs_per_point'] * s.n, (cnt['nMAC'], ncall, meta['macs_per_point'], s.n)
    assert all(p['c_norm'] > 0 for p in P if p['trace_gate_on'] is True and not _pre(p)), 'a charged gated-on pass without a net term'

def test_c_net_calls_with_est(models):
    """NEdrop + mid gate: the pass-net calls (not the NN3 estimator's) == gated-on passes - passes stopped before the net"""
    g = _mid_gate(); s = _build(*_with(ARMS['NEdrop'], pass_gate=g))
    calls = []; f0 = s._nn_infer
    s._nn_infer = lambda net, x: (calls.append(net is s._ml_pass[0]), f0(net, x))[1]
    rec = _run(s, trace=True)[3]; P = _passes(rec)
    on = sum(1 for p in P if p['trace_gate_on'] is True); npre = sum(1 for p in P if _pre(p))
    assert sum(calls) == on - npre and on - npre > 0, (sum(calls), on, npre)

# ------------------------------------------------------------------------------------------------ (d) old arms unchanged
@pytest.mark.parametrize('arm', ['base', 'est', 'NE', 'NEloop', 'N2', 'NEdrop'])
def test_d_absent_equals_none(models, arm):
    sc, o = ARMS[arm]
    assert _same(_run(_build(sc, o)), _run(_build(sc, dict(o, pass_gate=None)))), f'{arm}: pass_gate=None != absent'

def _head_rhem3():
    """the committed (HEAD) rhem3.py, loaded as a sibling module of the package (relative imports resolve); None if git fails"""
    here = os.path.dirname(R3.__file__)
    try: src = subprocess.run(['git', 'show', 'HEAD:./rhem3.py'], cwd=here, capture_output=True, check=True).stdout
    except Exception: return None
    name = 'HighOrderIntegration.integrators.sanaa._rhem3_head_gate'
    spec = importlib.util.spec_from_loader(name, loader=None); mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(here, 'rhem3.py'); mod.__package__ = 'HighOrderIntegration.integrators.sanaa'
    sys.modules[name] = mod; exec(compile(src, mod.__file__, 'exec'), mod.__dict__)
    return mod

def _full(s):
    """final state, every counter, the e_prev log, the ledger PER-KEY totals (the component split is not compared: the
    bookkeeping tags move charges between components by design)"""
    eq = s.p; from test_nn2only_trace import NT
    from HighOrderIntegration.benchmark import protocols as PR, step_profile as SP
    u = s.advance(eq.u0(), eq.T / NT, eq.T, start=PR.START)
    return u, SP.counter_values(s.c), list(s.e_log), s.c.led.totals_by_key()

@pytest.mark.parametrize('arm', ['base', 'est', 'NE', 'NEloop', 'N2'])
def test_d_old_arms_equal_head(models, arm, monkeypatch):
    H = _head_rhem3()
    if H is None: pytest.skip('git HEAD rhem3.py not available')
    sc, o = ARMS[arm]; now = _full(_build(sc, o))
    monkeypatch.setattr(REG, 'RHEM3', H.RHEM3)
    old = _full(_build(sc, o))
    assert np.array_equal(now[0], old[0]), f'{arm}: final state differs from HEAD'
    assert now[1] == old[1], f'{arm}: counters differ: ' + str({k: (now[1][k], old[1].get(k)) for k in now[1] if now[1][k] != old[1].get(k)})
    assert now[2] == old[2], f'{arm}: e_prev log differs from HEAD'
    ka = set(now[3]) | set(old[3])
    assert now[3] == old[3], f'{arm}: ledger per-key totals differ: ' + str({k: (now[3].get(k), old[3].get(k)) for k in ka if now[3].get(k) != old[3].get(k)})

def test_d_gate_needs_drop(models):
    """pass_gate needs a gateable rule: drop_corr, or (23 Oct, tests/test_rhem3_stop_options.py) corrected_rate; the plain N2 rule refuses it"""
    with pytest.raises(ValueError): _build(*_with(N2, pass_gate=0.1))
    _build('rHEM3-base', dict(pass_net='n2_v3', pass_stop='corrected_rate', pass_gate=0.1))

# ------------------------------------------------------------------------------------------------ (e) trace on == trace off
def _qmeas_recorder(s, rec):
    """record every assignment of s._q_meas as (index of the next trace pass row, value): a per-instance subclass with a
    property (record-only; getattr(s, '_q_meas', default) keeps its default before the first assignment)"""
    ev = []; base = type(s)
    def _get(me):
        if '_qm_val' not in me.__dict__: raise AttributeError('_q_meas')
        return me.__dict__['_qm_val']
    def _set(me, v): me.__dict__['_qm_val'] = v; ev.append((len(rec['passes']), float(v)))
    s.__class__ = type(base.__name__, (base,), {'_q_meas': property(_get, _set)})
    return ev

def _traced(a):
    from HighOrderIntegration.ml.validation import fullT as FT
    from HighOrderIntegration.benchmark import step_profile as SP
    from test_nn2only_trace import NT
    s = _build(*a); rec, on, off = FT.attach_v3_trace(s); ev = _qmeas_recorder(s, rec); on()
    try: u = s.advance(s.p.u0(), s.p.T / NT, s.p.T, start=__import__('HighOrderIntegration.benchmark.protocols', fromlist=['START']).START)
    finally: off()
    return (u, SP.counter_values(s.c), dict(s.c.led.counts), rec), ev

def _chain(P):
    """(prev, row) for consecutive passes k-1, k of the same attempt with no refresh in between (the gate q / rate of row
    are then formed from prev's quantities)"""
    for a, b in zip(P, P[1:]):
        if (a['step'], a['attempt']) == (b['step'], b['attempt']) and b['k'] == a['k'] + 1 and b['refreshed_so_far'] == a['refreshed_so_far']: yield a, b

@pytest.mark.parametrize('which', ['N2drop', 'NEdrop'])
def test_e_trace_on_equals_off(models, which):
    g = _mid_gate(); a = _with(N2DROP if which == 'N2drop' else ARMS['NEdrop'], pass_gate=g)
    off = _run(_build(*a)); on, ev = _traced(a)
    assert _same(off, on), f'{which} gate {g}: the trace changed the run'
    P = on[3]['passes']; Pp = [p for p in P if p['mode'] == 'picard']; assert Pp
    for p in Pp:
        assert p['trace_gate_on'] in (True, False)
        assert p['trace_gate_on'] == (p['trace_gate_q'] > g), p        # on <=> q > q_gate
        if p['trace_gate_on'] is False: assert p['c_norm'] == 0.0, p    # gated off: plain Picard, c_k = 0
    # pass 0: the gate reads the CARRIED _q_meas (the last assignment before this pass; 1e-3 before any)
    n0 = 0
    for i, p in enumerate(P):
        if p['mode'] != 'picard' or p['k'] != 0: continue
        prior = [v for j, v in ev if j <= i]; want = prior[-1] if prior else 1e-3
        assert p['trace_gate_q'] == want, (i, p['trace_gate_q'], want); n0 += 1
    assert n0 > 0
    # k >= 1: after a gated-off pass q = |d_k| / |D_{k-1}| (D = the applied update); after a gated-on pass q = the Phi-secant = the stop rate
    n_off = n_on = 0
    for a_, b in _chain(Pp):
        if a_['trace_gate_on'] is False:
            assert math.isclose(b['trace_gate_q'], b['d_norm'] / a_['dc_norm'], rel_tol=1e-12), (a_, b); n_off += 1
        elif b['trace_gate_on'] is True:
            assert b['trace_gate_q'] == b['q_stop'], (a_, b); n_on += 1
    assert n_off > 0 and n_on > 0, (n_off, n_on)
    assert any(p['trace_gate_on'] and p['c_norm'] > 0 for p in Pp)

def test_e_off_after_on_is_a_base_pass(models):
    """a gated-off pass right after a gated-on pass is a BASE pass: its rate test rho, its stop rate and its stop bound use the
    applied |D_{k-1}| (= base's nd_prev), c_k = 0, the bound carries no net term, and it stops exactly when the base test (or
    the floor) holds"""
    g = _mid_gate(); (_, _, _, rec), _ = _traced(_with(N2DROP, pass_gate=g))
    P = _passes(rec)
    rates = {(r['step'], r['attempt'], r['k']): r for r in rec['rates'] if 'test' not in r}
    n = 0
    for a_, b in _chain(P):
        if not (a_['trace_gate_on'] is True and b['trace_gate_on'] is False): continue
        q = b['d_norm'] / a_['dc_norm']                                  # |d_k| / |D_{k-1}|, D_{k-1} = d_{k-1} + c_{k-1} applied
        r = rates[(b['step'], b['attempt'], b['k'])]
        assert math.isclose(r['rho'], q, rel_tol=1e-12), ('rate test', r['rho'], q)
        assert math.isclose(b['q_stop'], q, rel_tol=1e-12), ('stop rate', b['q_stop'], q)
        assert b['c_norm'] == 0.0 and b['dc_norm'] == b['d_norm'], b
        assert math.isclose(b['base_bound'], R3.stop_factor(q, 'exact') * b['d_norm'], rel_tol=1e-12), b
        assert b['nn2_bound'] == b['base_bound'], b                      # no |c_k| term on a gated-off pass
        assert b['stopped'] == (b['base_ok'] or b['floor_ok']), b
        n += 1
    assert n > 0, f'gate {g}: no gated-off pass right after a gated-on pass on the toy'

def test_e_trace_gate_on_blank_without_gate(models):
    rec = _run(_build(*ARMS['NEdrop']), trace=True)[3]
    assert all(p['trace_gate_on'] == '' for p in _passes(rec))
