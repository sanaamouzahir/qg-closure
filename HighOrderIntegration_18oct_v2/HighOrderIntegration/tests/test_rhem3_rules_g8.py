"""The rHEM3 rule set g8_20261025 = g7_20261024 + rule 8 (net withdrawal; integrators/sanaa/rhem3.py module top). Laptop toy cells
only (F3 / F4 / F6 at M = 24, the synthetic v3 nets of tests/test_nn2only_trace.py), real modules, seconds per case.
  pin   g7_20261024 BIT-IDENTICAL to rhem3.py at 57088e44 (the last commit before g8) on every job arm (final state, counters, e_prev
        log, ledger counts, per-pass trace); g6 stays pinned to ea95704a by tests/test_rhem3_rules_g7.py
  same  g8 == g7 bit for bit on every run in which rule 8 never fires (m_net_withdrawn_steps == 0)
  rule8 the traffic-flow mechanism of job 1903872 on one tiny cell: a net whose correction over-relaxes the iteration
        (c_k = 3 d_k, D_k = 4 d_k) while plain Phi contracts. g7: the rate test rejects every main step -> sub-step fallback
        (rejected regime). g8: the net is withdrawn in every step, no fallback, the state equals the base arm's to the stop
        tolerance; the trace marks the withdrawal (net_withdrawn, fb_reason) and stays bit-identical to the untraced run; every
        withdrawal happened with q_Phi < picard_rate; the base arm (no net) is unchanged by g8"""
import os, subprocess, sys, importlib.util
import numpy as np, pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_nn2only_trace import models          # noqa: F401  (the synthetic-nets module fixture)
from test_rhem3_rules_g7 import JOB_ARMS, CELLS, _eq, _full, _same
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators import registry as REG
from HighOrderIntegration.integrators.base import Integrator
from HighOrderIntegration.integrators.sanaa import rhem3 as R3
from HighOrderIntegration.benchmark import protocols as PR, run_metrics as RM, step_profile as SP
from HighOrderIntegration.ml.validation import fullT as FT

G7, G8 = R3.RULES_G7, R3.RULES_G8
PIN_G7 = '57088e44'


def test_g8_opt_in_flags(models):
    assert R3.RULES_DEFAULT == G7 and G8 == 'g8_20261025' and G8 in R3.RULES_V
    s = REGISTRY['rHEM3-base'](_eq('F3'), backend=PR.BACKEND, pass_net='n2_v3', rules_v=G8)
    assert s._g8 and s._g7 and s._g6 and s._picard_rate == 0.98 and s._qcap == 0.98
    g = REGISTRY['rHEM3-base'](_eq('F3'), backend=PR.BACKEND, pass_net='n2_v3')
    assert g.rules_v == G7 and not g._g8 and g._g7
    assert 'm_net_withdrawn_steps' in RM.DEFS and RM.METRICS_VERSION == 'run_metrics_v3_20261025'


@pytest.fixture(scope='module')
def pinned_g7():
    here = os.path.dirname(R3.__file__)
    try: src = subprocess.run(['git', 'show', f'{PIN_G7}:./rhem3.py'], cwd=here, capture_output=True, check=True).stdout
    except Exception as e: pytest.fail(f'git show {PIN_G7}: {e}')      # never skipped: this is the bit-identity evidence
    assert b"RULES_G7 = 'g7_20261024'" in src and b'RULES_G8' not in src
    name = 'HighOrderIntegration.integrators.sanaa._rhem3_pinned_57088e44'
    spec = importlib.util.spec_from_loader(name, loader=None); mod = importlib.util.module_from_spec(spec)
    mod.__file__ = os.path.join(here, 'rhem3.py'); mod.__package__ = 'HighOrderIntegration.integrators.sanaa'
    sys.modules[name] = mod; exec(compile(src, mod.__file__, 'exec'), mod.__dict__)
    return mod


PIN_CASES = [(a, f, None) for a in JOB_ARMS for f in CELLS] + [(a, 'F3', 0.05) for a in ('base', 'N2', 'N2_Drate', 'N2loop_Drate_gate20')] \
            + [(a, 'F4', 0.3) for a in ('base', 'N2_Drate')]


@pytest.mark.parametrize('case', PIN_CASES, ids=['-'.join(str(x) for x in c) for c in PIN_CASES])
def test_pin_g7_bit_identical_to_57088e44(models, pinned_g7, monkeypatch, case):
    arm, fam, pr = case; sc, o = JOB_ARMS[arm]; o = dict(o, **({} if pr is None else dict(picard_rate=pr)))
    now = _full(sc, o, fam)
    with monkeypatch.context() as m:
        m.setattr(REG, 'RHEM3', pinned_g7.RHEM3); old = _full(sc, o, fam)
    _same(now, old, f'g7 {case}')


@pytest.mark.parametrize('case', PIN_CASES, ids=['-'.join(str(x) for x in c) for c in PIN_CASES])
def test_g8_equals_g7_when_rule8_never_fires(models, case):
    arm, fam, pr = case; sc, o = JOB_ARMS[arm]; o = dict(o, **({} if pr is None else dict(picard_rate=pr)))
    eq = _eq(fam); s = REGISTRY[sc](eq, backend=PR.BACKEND, **dict(o, rules_v=G8)); s.advance(eq.u0(), eq.T / CELLS[fam][1], eq.T, start=PR.START)
    if s._rs.n_net_withdrawn: pytest.skip(f'rule 8 fired ({s._rs.n_net_withdrawn} steps): g8 legitimately differs from g7 here')
    a = _full(sc, dict(o, rules_v=G8), fam); b = _full(sc, dict(o, rules_v=G7), fam)
    # identical except the bookkeeping of rule 8's own test: at a would-be rejection g8 forms q_Phi (2 axpy + 2 norm, ledger
    # component 'bk', excluded from every cost under nofeat_nobk_arith_v1) and finds q_Phi >= picard_rate (no withdrawal)
    nb = lambda c: {k: v for k, v in c.items() if k[0] != 'bk'}
    _same(a[:4] + (nb(a[4]),) + a[5:], b[:4] + (nb(b[4]),) + b[5:], f'g8 vs g7 {case}')
    d = {k[1]: a[4].get(k, 0) - b[4].get(k, 0) for k in set(a[4]) | set(b[4]) if k[0] == 'bk' and a[4].get(k, 0) != b[4].get(k, 0)}
    assert set(d) <= {f'axpy[n={eq.n}]', f'norm[n={eq.n}]'} and len(set(d.values())) <= 1 and all(v > 0 and v % 2 == 0 for v in d.values()), d


# ------------------------------------------------------------------------------------------------------------ rule 8
BETA = 3.0      # c_k = 3 d_k: D_k = 4 d_k, the relaxed map's factor 1 - 4 (1 - q) leaves the unit disc while plain Phi contracts
NT = 16         # F3, M = 24: the base arm takes every step without a fallback (checked below)
RULE8_ARMS = ('N2', 'N2_Drate', 'N2loop_Drate_gate20')


def _overrelax(s):
    """the pass net replaced by an over-relaxing correction c_k = BETA d_k (the feature builder returns BETA d_k with unit scale,
    the forward is the identity): the in-loop net of job 1903872 on traffic flow did the same in effect (|c_k|/|d_k| grew,
    |D_k| stalled, the rate test failed while q_Phi stayed < 0.7)"""
    def feat(fn, *a, **k):
        out = Integrator._feat(s, fn, *a, **k); dup = FT._closure_cell(fn, 'dup')
        return out if dup is None else (np.array([BETA * dup]), 1.0)
    s._feat = feat; s._nn_infer = lambda net, x: x
    return s


def _run(arm, rules, bad=True, traced=False):
    sc, o = JOB_ARMS[arm]; eq = _eq('F3'); s = REGISTRY[sc](eq, backend=PR.BACKEND, **dict(o, rules_v=rules))
    if bad and o.get('pass_net'): _overrelax(s)
    rec = None
    if traced:
        rec, on, off = FT.attach_v3_trace(s); on()
    try: u = s.advance(eq.u0(), eq.T / NT, eq.T, start=PR.START)
    finally:
        if traced: off()
    return s, u, rec


@pytest.fixture(scope='module')
def base_state(models):
    s, u, _ = _run('base', G7, bad=False); c = SP.counter_values(s.c)
    assert c['nsubfb'] == 0 and s._rs.n_net_withdrawn == 0
    s8, u8, _ = _run('base', G8, bad=False)
    assert np.array_equal(u, u8) and SP.counter_values(s8.c) == c and s8.c.led.counts == s.c.led.counts    # no net: g8 == g7
    return u


@pytest.mark.parametrize('arm', RULE8_ARMS)
def test_rule8_withdraws_the_net_instead_of_the_substep_fallback(models, base_state, arm):
    s7, u7, _ = _run(arm, G7); c7 = SP.counter_values(s7.c); main = s7._rs.n_main_steps
    assert main > 0 and c7['nsubfb'] == main and s7._rs.n_net_withdrawn == 0       # g7: every main step redone by sub-steps
    s8, u8, _ = _run(arm, G8); c8 = SP.counter_values(s8.c)
    assert c8['nsubfb'] == 0 and s8._rs.n_net_withdrawn == s8._rs.n_main_steps > 0   # g8: withdrawn once per step, no fallback
    assert RM.fields(s8)['m_net_withdrawn_steps'] == float(s8._rs.n_net_withdrawn) and RM.fields(s7)['m_net_withdrawn_steps'] == 0.0
    rel = float(np.linalg.norm(u8 - base_state) / np.linalg.norm(base_state))
    assert rel < 1e-5, f'{arm}: g8 state differs from base by {rel:.2e}'           # plain-Phi continuation converges to the base step
    tag = s8._fb_reason
    assert tag[0] == 'net_withdrawn' and tag[3] < s8._picard_rate and tag[4] in ('pre-net', 'post-net')


@pytest.mark.parametrize('arm', RULE8_ARMS)
def test_rule8_trace_records_the_withdrawal_and_keeps_the_run(models, arm):
    s0, u0, _ = _run(arm, G8)
    s, u, rec = _run(arm, G8, traced=True)
    assert np.array_equal(u, u0) and SP.counter_values(s.c) == SP.counter_values(s0.c) and s.c.led.counts == s0.c.led.counts
    wd = [p for p in rec['passes'] if p.get('net_withdrawn') is True]
    tags = [p['fb_reason'] for p in rec['passes'] if p.get('fb_reason', '').startswith("('net_withdrawn'")]
    assert wd and len(tags) == s._rs.n_net_withdrawn
    for t in tags:
        k, rate, q, where = eval(t)[1:]                     # the scheme's own record tuple (repr)
        assert q < 0.98 and (rate > 0.98) and where in ('pre-net', 'post-net')
    steps = {p['step'] for p in wd}
    assert all(p['c_norm'] == 0.0 for p in rec['passes'] if p['step'] in steps and p.get('net_withdrawn') is True and p['fb_reason'] == '')
