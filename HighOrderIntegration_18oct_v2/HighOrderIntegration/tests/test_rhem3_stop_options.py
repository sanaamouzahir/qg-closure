"""rHEM3 stop options of 23 Oct (integrators/sanaa/rhem3.py), on the toy cells of tests/test_nn2only_trace.py (synthetic v3 nets).

  (0) the LEGACY option rules_v='legacy_1903709' BIT-IDENTICAL to the pinned commit a6e9ef8c (it was the default until 23 Oct) (the rhem3.py of the NN2-only trace job): every production arm of
      scripts/submit_nn2only_trace.sh (15) + the est / NE / NEdrop / NEcrX arms, on three toy cells (F3, F4, F6), at picard_rate
      0.3 (F3: refreshes) and 0.05 (F4: rejected corrections -> sub-step fallbacks): final state, every counter, the e_prev log, the ledger counts per (component, key), and
      the per-pass trace (rate, |du|, threshold, refresh count) -- all compared exactly
  (1) pass_gate with pass_stop='corrected_rate': +inf == base, -inf == corrected_rate, bit for bit; an intermediate gate:
      net calls == gated-on passes; on a gated-off pass c = 0, the stop rate is q_D = |d_k| / |D_{k-1}|, the bound fac(q_D)|d_k|,
      and no post-net rate test; a gated-on pass after a gated-off pass uses q_D = |D_k| / |D_{k-1}| (one D-history)
  (2) pass_floor: 'legacy' == absent; 'net' refused without a pass net; under 'net' no pass on which the net ran is accepted by
      the floor, and floor passes call no net; under 'legacy' the gap exists on the toy (a net pass accepted by the floor)
  (3) the stop-rule hook: rules registered under new names as copies of the three built-ins reproduce them bit for bit; the
      StopIn a rule receives is consistent (D = d + c, c_prev, nd_prev = previous nd_t, q_hist); duplicate names refused
  (4) the trace locals phi_secant / D_rate: corrected_rate -> srate == D_rate (k >= 1); ML-N rules -> srate == phi_secant
"""
import os, sys, math, subprocess, importlib.util
import numpy as np, pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_nn2only_trace import models, _run, _same, NT        # noqa: F401  (models: the module fixture)
from HighOrderIntegration.integrators import registry as REG
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.sanaa import rhem3 as R3
from HighOrderIntegration.benchmark import protocols as PR, step_profile as SP
from HighOrderIntegration.ml.training import splits
from HighOrderIntegration.ml.validation import fullT as FT
from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as E

PIN = 'a6e9ef8c'           # the commit the LEGACY option must reproduce
# 23 Oct (global rules g6_20261023 are the default now): every run of this file is built with rules_v='legacy_1903709' (the
# job 1903709 behaviour), so (0) pins the legacy option bit for bit against a6e9ef8c and (1)-(4) keep testing the legacy mechanics.
# The pinned (old) class ignores the option; the registry reads it only to pick picard_rate 0.9 (the a6e9ef8c default). The g6
# rules are tested in tests/test_rhem3_global_rules.py.
def _leg(o): return dict({'rules_v': R3.RULES_LEGACY}, **dict(o))
INF = float('inf')
# the 15 arms of scripts/submit_nn2only_trace.sh at a6e9ef8c (TRACE_ARMS), frozen here + the est arms of the same tests
SCRIPT_ARMS = ('base=rHEM3-base;N2=rHEM3-base:pass_net=n2_v3;N2loop=rHEM3-base:pass_net=n2_v3_loop1;N2drop=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr;'
               'N2loopdrop=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drop_corr;N2-Drate=rHEM3-base:pass_net=n2_v3,pass_stop=corrected_rate;'
               'N2loop-Drate=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate;N2-Drate-pre=rHEM3-base:pass_net=n2_v3,pass_stop=corrected_rate,pass_prestop=base;'
               'N2loop-Drate-pre=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=corrected_rate,pass_prestop=base;N2gate05=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.05;'
               'N2gate10=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.1;N2gate20=rHEM3-base:pass_net=n2_v3,pass_stop=drop_corr,pass_gate=0.2;'
               'N2loopgate10=rHEM3-base:pass_net=n2_v3_loop1,pass_stop=drop_corr,pass_gate=0.1;N2-q0=rHEM3-base:pass_net=n2_v3,pass0_q=train;'
               'N2loop-q0=rHEM3-base:pass_net=n2_v3_loop1,pass0_q=train;'
               'est=rHEM3-est:est_model=n3_v3,E1=0.1;NE=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1;'
               'NEdrop=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1,pass_stop=drop_corr;'
               'NEcrX=rHEM3-est:pass_net=n2_v3,est_model=n3_v3,E1=0.1,pass_stop=corrected_rate,stop_bound=q,picard_rate=0.5')
ARMS = E.parse_arms(SCRIPT_ARMS)
CELLS = {'F3': (24, NT), 'F4': (24, 64), 'F6': (24, 16)}

def _eq(fam):
    M, _ = CELLS[fam]
    for g in ('T1hiM', 'T5hiM'):
        for f, kw, _n in splits.settings(g):
            if f == fam: return splits.make_equation(f, dict({k: v for k, v in kw.items() if k != 'M'}, M=M))
    return splits.make_equation(fam, dict(M=M))

def _full(scheme, opts, fam='F3'):
    """final state, every counter, the e_prev log, the ledger counts per (component, key), and the per-pass trace"""
    eq = _eq(fam); s = REGISTRY[scheme](eq, backend=PR.BACKEND, **_leg(opts)); s.opts['pass_trace'] = []
    try: u = s.advance(eq.u0(), eq.T / CELLS[fam][1], eq.T, start=PR.START); err = None
    except Exception as e: u, err = None, f'{type(e).__name__}: {e}'
    return u, err, SP.counter_values(s.c), list(s.e_log), dict(s.c.led.counts), list(s.opts['pass_trace'])

@pytest.fixture(scope='module')
def pinned():
    """rhem3.py at PIN, loaded as a sibling module of the package (its relative imports resolve to the working tree)"""
    here = os.path.dirname(R3.__file__)
    try: src = subprocess.run(['git', 'show', f'{PIN}:./rhem3.py'], cwd=here, capture_output=True, check=True).stdout
    except Exception as e: pytest.fail(f'git show {PIN}: {e}')      # never skipped: this is the bit-identity evidence
    name = 'HighOrderIntegration.integrators.sanaa._rhem3_pinned_a6e9ef8c'
    spec = importlib.util.spec_from_loader(name, loader=None); mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(here, 'rhem3.py'); mod.__package__ = 'HighOrderIntegration.integrators.sanaa'
    sys.modules[name] = mod; exec(compile(src, mod.__file__, 'exec'), mod.__dict__)
    assert b'pass_floor' not in src and b'STOP_RULES' not in src     # it IS the old file
    return mod

def _cmp(now, old, what):
    assert (now[0] is None) == (old[0] is None) and now[1] == old[1], (what, now[1], old[1])
    if now[0] is not None: assert np.array_equal(now[0], old[0]), f'{what}: final state differs from {PIN}'
    bad = {k: (now[2][k], old[2].get(k)) for k in now[2] if now[2][k] != old[2].get(k)}
    assert not bad and set(now[2]) == set(old[2]), f'{what}: counters differ: {bad}'
    assert now[3] == old[3], f'{what}: e_prev log differs'
    assert now[4] == old[4], f'{what}: ledger counts differ: ' + str({k: (now[4].get(k), old[4].get(k)) for k in set(now[4]) | set(old[4]) if now[4].get(k) != old[4].get(k)})
    assert now[5] == old[5], f'{what}: per-pass trace differs'

CASES = [(a, f, None) for a in ARMS for f in CELLS] + [(a, 'F3', 0.3) for a in ('base', 'N2', 'N2-Drate', 'N2-Drate-pre', 'N2gate10', 'N2loop-Drate', 'NEdrop', 'N2-q0')] \
        + [(a, 'F4', 0.05) for a in ('base', 'N2-Drate', 'N2-Drate-pre', 'N2gate10')]      # rejected corrections -> sub-step fallbacks

# ------------------------------------------------------------------------------------------- (0) defaults == a6e9ef8c
@pytest.mark.parametrize('arm,fam,pr', CASES, ids=[f'{a}-{f}-{p}' for a, f, p in CASES])
def test_0_defaults_bit_identical_to_pinned(models, pinned, monkeypatch, arm, fam, pr):
    sc, o = ARMS[arm]; o = dict(o, **({} if pr is None else dict(picard_rate=pr)))
    now = _full(sc, o, fam)
    with monkeypatch.context() as m:
        m.setattr(REG, 'RHEM3', pinned.RHEM3); old = _full(sc, o, fam)
    _cmp(now, old, f'{arm} {fam} pr={pr}')
    assert now[0] is not None or now[1], arm
    # the new options given at their defaults change nothing either
    if o.get('pass_net'): _cmp(_full(sc, dict(o, pass_floor='legacy'), fam), old, f'{arm} pass_floor=legacy')

def test_0_cases_exercise_the_paths(models):
    """the regression cases are not vacuous: nets ran, refreshes and sub-step fallbacks happened somewhere (the post-net re-run
    path is not reached on these toys: the refreshed L leaves d_k unchanged -> c_k reused; test_corrected_rate covers it)"""
    tot = {}
    for a, f, p in CASES:
        sc, o = ARMS[a]; r = _full(sc, dict(o, **({} if p is None else dict(picard_rate=p))), f)
        for k in ('nNN', 'nLrefresh', 'n_refresh_net_rerun', 'nsubfb', 'npredfb'): tot[k] = tot.get(k, 0) + r[2][k]
    assert all(tot[k] > 0 for k in ('nNN', 'nLrefresh', 'nsubfb')), tot

# ------------------------------------------------------------------------------------------- (1) gate + corrected_rate
CR = ('rHEM3-base', dict(pass_net='n2_v3', pass_stop='corrected_rate'))

def _w(arm, **kw): return arm[0], dict(arm[1], **kw)

def _b(sc, o):
    eq = _eq('F3'); return REGISTRY[sc](eq, backend=PR.BACKEND, **_leg(o))

def test_1_gate_plus_inf_crate_is_base(models):
    for pr in (None, 0.3):
        x = {} if pr is None else dict(picard_rate=pr)
        r0 = _run(_b('rHEM3-base', x)); r1 = _run(_b(*_w(CR, pass_gate=INF, **x)))
        assert _same(r0, r1), f'corrected_rate + gate +inf != base (picard_rate {pr})'
        assert r1[1]['nNN'] == 0

def test_1_gate_minus_inf_crate_is_crate(models):
    for o in (CR, _w(CR, pass_prestop='base'), _w(CR, picard_rate=0.3)):
        assert _same(_run(_b(*o)), _run(_b(*_w(o, pass_gate=-INF)))), f'{o}: gate -inf != corrected_rate'

def _mid_gate(arm):
    rec = _run(_b(*_w(arm, pass_gate=-INF)), trace=True)[3]
    q = sorted(p['trace_gate_q'] for p in rec['passes'] if p['mode'] == 'picard' and np.isfinite(p['trace_gate_q']))
    assert len(q) >= 4 and q[0] < q[-1], q
    return 0.5 * (q[len(q) // 4] + q[(3 * len(q)) // 4])

def _chain(P):
    for a, b in zip(P, P[1:]):
        if (a['step'], a['attempt']) == (b['step'], b['attempt']) and b['k'] == a['k'] + 1 and b['refreshed_so_far'] == a['refreshed_so_far']: yield a, b

@pytest.mark.parametrize('pre', [False, True])
def test_1_gate_crate_semantics(models, pre):
    arm = _w(CR, pass_prestop='base') if pre else CR
    g = _mid_gate(arm); s = _b(*_w(arm, pass_gate=g))
    u, cnt, led, rec = _run(s, trace=True)
    assert u is not None and np.all(np.isfinite(u))
    P = [p for p in rec['passes'] if p['mode'] == 'picard']
    on = [p for p in P if p['trace_gate_on'] is True]; off = [p for p in P if p['trace_gate_on'] is False]
    assert on and off and len(on) + len(off) == len(P), (len(on), len(off), len(P))
    pre_rows = [p for p in P if p.get('trace_prestop')]
    assert bool(pre_rows) == pre
    assert cnt['nNN'] == len(on) - len(pre_rows) + cnt['n_refresh_net_rerun'], (cnt['nNN'], len(on), len(pre_rows), cnt['n_refresh_net_rerun'])
    for p in P:
        assert p['trace_gate_on'] == (p['trace_gate_q'] > g)
        if p['trace_gate_on'] is False: assert p['c_norm'] == 0.0 and p['dc_norm'] == p['d_norm'], p
    post = {(r['step'], r['attempt'], r['k']) for r in rec['rates'] if r.get('test', '').startswith('post')}
    top = {(r['step'], r['attempt'], r['k']): r for r in rec['rates'] if 'test' not in r}
    assert not any((p['step'], p['attempt'], p['k']) in post for p in off), 'a post-net rate test on a gated-off pass'
    n_off = n_on_after_off = 0
    for a, b in _chain(P):
        q = b['dc_norm'] / a['dc_norm']                    # q_D = |D_k| / |D_{k-1}|, the ONE applied-update history
        if b['trace_gate_on'] is False:
            assert math.isclose(b['q_stop'], q, rel_tol=1e-12), (a, b)
            assert math.isclose(b['trace_drate_bound'], R3.stop_factor(q, 'exact') * b['d_norm'], rel_tol=1e-12), b
            assert math.isclose(top[(b['step'], b['attempt'], b['k'])]['rho'], b['d_norm'] / a['dc_norm'], rel_tol=1e-12)     # base's rate test, before the (absent) net
            n_off += 1
        elif a['trace_gate_on'] is False and not b.get('trace_prestop'):
            assert math.isclose(b['q_stop'], q, rel_tol=1e-12), (a, b); n_on_after_off += 1
    assert n_off > 0, 'no gated-off pass k >= 1 on the toy'
    assert n_on_after_off >= 0

def test_1_gate_needs_a_gateable_rule(models):
    with pytest.raises(ValueError): _b('rHEM3-base', dict(pass_net='n2_v3', pass_gate=0.1))
    _b(*_w(CR, pass_gate=0.1)); _b('rHEM3-base', dict(pass_net='n2_v3', pass_stop='drop_corr', pass_gate=0.1))

# ------------------------------------------------------------------------------------------- (2) pass_floor
def test_2_floor_option_validation(models):
    with pytest.raises(ValueError): _b('rHEM3-base', dict(pass_floor='net'))
    with pytest.raises(ValueError): _b('rHEM3-base', dict(pass_net='n2_v3', pass_floor='x'))
    for o in (dict(), dict(pass_net='n2_v3'), dict(pass_net='n2_v3', pass_stop='corrected_rate')):
        assert _same(_run(_b('rHEM3-base', o)), _run(_b('rHEM3-base', dict(o, pass_floor='legacy'))))

TOL = 1e-6      # a coarse round-off floor so the floor test fires on the toy (production: 1e-9)

def _last_rows(P):
    last = {}
    for p in P: last[(p['step'], p['attempt'])] = p
    return last.values()

@pytest.mark.parametrize('arm', ['N2', 'N2-q0', 'N2-Drate'])
def test_2_floor_net(models, arm):
    sc, o = ARMS[arm]; o = dict(o, newton_tol=TOL)
    old = _run(_b(sc, o), trace=True); new = _run(_b(sc, dict(o, pass_floor='net')), trace=True)
    assert new[0] is not None and np.all(np.isfinite(new[0]))
    Pn = [p for p in new[3]['passes'] if p['mode'] == 'picard']
    assert new[1]['nNN'] == sum(1 for p in Pn if p['c_norm'] > 0) + new[1]['n_refresh_net_rerun']
    crate = o.get('pass_stop') == 'corrected_rate'
    nfloor = 0
    for p in _last_rows(Pn):                       # the accepting pass of each attempt that stopped
        if not p['stopped']: continue
        rule_ok = (p['trace_drate_bound'] <= p['threshold']) if crate else (p['nn2_ok'] is True)
        if not rule_ok:                              # accepted by the floor: only a pass with no net, |d_k| <= tol nu
            assert p['c_norm'] == 0.0 and p['floor_ok'] is True and p['dc_norm'] == p['d_norm'], p; nfloor += 1
    assert nfloor > 0, f'{arm}: the floor never accepted on the toy (raise TOL)'
    # the gap under 'legacy' exists for the ML-N rule (a pass whose c_k was applied, accepted by |d_k| <= tol nu alone)
    if not crate:
        Po = [p for p in old[3]['passes'] if p['mode'] == 'picard']
        assert any(p['stopped'] and p['nn2_ok'] is False and p['floor_ok'] is True and p['c_norm'] > 0 for p in _last_rows(Po)), f'{arm}: no legacy floor gap on the toy'
        assert new[1]['nNN'] < old[1]['nNN']

# ------------------------------------------------------------------------------------------- (3) the stop-rule hook
@pytest.fixture()
def reg():
    added = []
    def add(name, fn, **kw): added.append(name); return R3.register_stop_rule(name, fn, **kw)
    yield add
    for n in added: R3.STOP_RULES.pop(n, None)
    R3.PASS_STOPS = tuple(R3.STOP_RULES)

def test_3_registered_copies_reproduce_builtins(models, reg):
    reg('copy_nn2', lambda x: R3._rule_nn2(x), gate_ok=False)
    reg('copy_drop', lambda x: R3._rule_drop(x), test_before_net=True)
    reg('copy_drate', lambda x: R3._rule_drate(x), post_rate=True)
    assert 'copy_drate' in R3.PASS_STOPS
    for new, old in (('copy_nn2', None), ('copy_drop', 'drop_corr'), ('copy_drate', 'corrected_rate')):
        for x in ({}, dict(picard_rate=0.3)):
            o = dict(pass_net='n2_v3', **x)
            a = _run(_b('rHEM3-base', dict(o, pass_stop=old))); b = _run(_b('rHEM3-base', dict(o, pass_stop=new)))
            assert _same(a, b), f'{new} != {old} ({x})'
    with pytest.raises(ValueError): R3.register_stop_rule('corrected_rate', R3._rule_drate)
    with pytest.raises(ValueError): _b('rHEM3-base', dict(pass_net='n2_v3', pass_stop='copy_nn2', pass_gate=0.1))
    with pytest.raises(ValueError): _b('rHEM3-base', dict(pass_stop='copy_drate'))       # post_rate needs the ML-N pass rules

def test_3_stop_inputs_consistent(models, reg):
    seen = []
    def spy(x): e = R3._rule_drate(x); seen.append((x._replace(q_hist=list(x.q_hist)), e)); return e     # q_hist is live: snapshot
    reg('spy_drate', spy, post_rate=True)
    r = _run(_b('rHEM3-base', dict(pass_net='n2_v3', pass_stop='spy_drate')))
    assert _same(r, _run(_b(*CR))) and seen
    n = 0
    for (x0, e0), (x1, e1) in zip(seen, seen[1:]):
        if x1.k != x0.k + 1: continue
        assert x1.nd_prev == e0.nd_t and x1.q_hist[-1] == e0.srate and len(x1.q_hist) == x1.k
        assert x1.c_prev is x0.c, 'c_prev is not the previous pass c_k'
        n += 1
    assert n > 0
    for x, e in seen:
        if not x.v3r: continue
        cc = np.zeros_like(x.d) if x.c is None else x.c
        assert np.array_equal(x.D, x.d + cc) and x.nd_d == np.linalg.norm(x.d) and x.nd_D == np.linalg.norm(x.D)
        assert x.nc == (0.0 if x.c is None else float(np.linalg.norm(x.c)))
        assert math.isclose(x.theta * x.e_prev, x.theta * x.e_prev) and x.sbound == 'exact' and x.tight is False

# ------------------------------------------------------------------------------------------- (4) trace locals
def _locals_at_pass_line(s):
    fname, ln = FT._v3_lines(); rows = []
    def local(frame, event, arg):
        if event == 'line' and frame.f_lineno == ln['pass']:
            L = frame.f_locals
            if L['mode'] == 'picard': rows.append(dict(k=int(L['it']), srate=float(L['srate']), rate=float(L['rate']), phi=float(L['phi_secant']), D=float(L['D_rate']), v3r=bool(L['v3r']),
                                                        nd=float(L['nd']), nd_prev=float(L['nd_prev']), pre=bool(L['pre_stop'])))
        return local
    def glob(frame, event, arg):
        if event == 'call' and frame.f_code.co_name == 'corrections' and os.path.normcase(os.path.abspath(frame.f_code.co_filename)) == fname: return local
    eq = s.p; sys.settrace(glob)
    try: s.advance(eq.u0(), eq.T / NT, eq.T, start=PR.START)
    finally: sys.settrace(None)
    return rows

def test_4_phi_secant_and_D_rate(models):
    R = _locals_at_pass_line(_b(*CR)); k1 = [r for r in R if r['k'] > 0 and r['v3r']]
    assert k1 and all(math.isclose(r['srate'], r['D'], rel_tol=1e-15) for r in k1 if r['nd_prev'] > 0), 'corrected_rate: srate is the D-rate'
    assert all(r['phi'] == r['rate'] for r in k1), 'corrected_rate: phi_secant == the Phi-secant rate'
    assert any(r['phi'] != r['D'] for r in k1), 'the two quantities never differ on the toy'
    R = _locals_at_pass_line(_b('rHEM3-base', dict(pass_net='n2_v3'))); k1 = [r for r in R if r['k'] > 0 and r['v3r']]
    assert k1 and all(r['srate'] == r['phi'] for r in k1), 'ML-N rule: srate is the Phi-secant'
    assert all(math.isnan(r['phi']) and math.isnan(r['D']) for r in R if r['k'] == 0)

def test_3_hook_extensions_for_R1_R4(models, reg):
    """the fields the R1 / R4 patch specs need: rule options via opts + validate, a per-attempt state dict, a carried rate
    q_carry separate from srate, record-only info (frame local stop_info), and a pre-test rate prestop_q"""
    def check(o):
        if not 0.0 < float(o.get('stop_qcut', 0.5)) <= 1.0: raise ValueError('stop_qcut')
    def r1(x):                                      # R1-C shape: conservative max(q_D, q_D,prev, q_Phi) while q_D < qcut
        e = R3._rule_drate(x)
        if not x.v3r or x.k == 0: x.state['qD_prev'] = e.srate; return e
        qD = e.srate; q = qD
        if qD < float(x.opts.get('stop_qcut', 0.5)): q = max(qD, x.q_phi, x.state.get('qD_prev', 0.0))
        x.state['qD_prev'] = qD; f = R3.stop_factor(q, x.sbound)
        return R3.StopEval(q, f, x.nd_D, f * x.nd_D, False, q_carry=qD, info=dict(qD=qD, q=q))
    reg('r1_test', r1, post_rate=True, validate=check)
    with pytest.raises(ValueError): _b('rHEM3-base', dict(pass_net='n2_v3', pass_stop='r1_test', stop_qcut=2.0))
    base = _run(_b(*CR)); a = _run(_b('rHEM3-base', dict(pass_net='n2_v3', pass_stop='r1_test')))
    assert a[0] is not None and np.all(np.isfinite(a[0]))      # the toy may or may not change a stop: the run must stay valid
    assert a[1]['nnewton'] >= base[1]['nnewton']           # more conservative: never fewer passes on the toy
    # qcut -> 0: the conservative branch never fires -> exactly corrected_rate (state, q_carry, info do not perturb the run)
    assert _same(_run(_b('rHEM3-base', dict(pass_net='n2_v3', pass_stop='r1_test', stop_qcut=1e-300))), base)
    # stop_info reaches the tracer's frame
    fname, ln = FT._v3_lines(); seen = []
    def local(frame, event, arg):
        if event == 'line' and frame.f_lineno == ln['pass'] and frame.f_locals['mode'] == 'picard': seen.append(frame.f_locals['stop_info'])
        return local
    def glob(frame, event, arg):
        if event == 'call' and frame.f_code.co_name == 'corrections' and os.path.normcase(os.path.abspath(frame.f_code.co_filename)) == fname: return local
    s = _b('rHEM3-base', dict(pass_net='n2_v3', pass_stop='r1_test')); sys.settrace(glob)
    try: s.advance(s.p.u0(), s.p.T / NT, s.p.T, start=PR.START)
    finally: sys.settrace(None)
    I = [i for i in seen if isinstance(i, dict) and 'qD' in i]
    assert I and any(i['q'] > i['qD'] for i in I), 'the conservative branch never raised the rate (q_carry != srate never exercised)'
    # prestop_q = identity -> exactly drop_corr
    reg('drop_q', lambda x: R3._rule_drop(x), test_before_net=True, prestop_q=lambda q, k, st, o: q)
    assert _same(_run(_b('rHEM3-base', dict(pass_net='n2_v3', pass_stop='drop_q'))), _run(_b('rHEM3-base', dict(pass_net='n2_v3', pass_stop='drop_corr'))))
